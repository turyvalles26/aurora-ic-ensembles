# =============================================================================
# Initial-Condition Ensembles for Aurora Without Retraining
# Arturo Valles, Daniel Ramos
# Based on: Bodnar et al., "A Foundation Model for the Earth System", Nature 2025
#
# WHAT THIS DOES
#   1. Reproduction: runs frozen Aurora-S on real ERA5 (WeatherBench 2) and
#      checks it against ERA5 and a persistence baseline.
#   2. Ensembles: 10 members per start date, two perturbation types:
#        - Gaussian: spatially white noise, scaled per variable/level
#        - Structured: scaled difference of two random past ERA5 states
#          ("random field perturbations", Magnusson et al. 2009; Bulte et al. 2025)
#      Both are amplitude-matched (same RMS per variable/level), so the only
#      difference between them is spatial structure.
#   3. Scoring: RMSE, CRPS (fair), spread-skill ratio (SSR), and the
#      variogram score (VS) + shuffle test for spatial structure.
#
# HOW TO RUN (Google Colab, free T4 GPU)
#   Runtime -> Change runtime type -> T4 GPU. Paste each "# %%" block into its
#   own cell and run them in order. Results are saved to Google Drive after
#   every start date, so a disconnect does not lose finished work.
# =============================================================================

# %% [0] Install + mount Drive  (uncomment in Colab)
# !pip install -q microsoft-aurora gcsfs zarr
# from google.colab import drive; drive.mount("/content/drive")

# %% [1] Imports and settings
import glob
import itertools
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import xarray as xr
from aurora import AuroraSmallPretrained, Batch, Metadata, rollout

ERA5_PATH = ("gs://weatherbench2/datasets/era5/"
             "1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr")
OUT_DIR = "/content/drive/MyDrive/aurora_ic_ensembles"
os.makedirs(OUT_DIR, exist_ok=True)

# Start dates (00 UTC). Proposal: 12 dev (2021) + 28 test (2022).
# Reduced pilot: 2 dev + 8 test. Add more test dates if time allows.
DEV_DATES = pd.to_datetime(["2021-01-05", "2021-01-19"])
TEST_DATES = pd.date_range("2022-01-01", periods=8, freq="4D")
# Pool of past states for structured perturbations (different years, same season,
# no overlap with dev/test dates).
POOL_DATES = pd.to_datetime(["2015-01-10", "2016-01-14", "2017-01-18",
                             "2018-01-22", "2019-01-26", "2020-01-30"])

N_MEMBERS = 10
STEPS = 20        # 20 x 6 h = 5 days (proposal: 15 days; reduced for time)
ALPHA = 0.05      # perturbation RMS = ALPHA x spatial std of each field (tuned on dev dates)
SEED = 0
COARSE = 6        # score on every 6th grid point = 1.5 deg (WeatherBench 2 resolution)
EVAL_VARS = [("z", 500, "geopotential"), ("q", 850, "specific_humidity")]
VS_P = 0.5        # variogram score exponent (Scheuerer & Hamill 2015)

SURF = {"2t": "2m_temperature", "10u": "10m_u_component_of_wind",
        "10v": "10m_v_component_of_wind", "msl": "mean_sea_level_pressure"}
ATMOS = {"z": "geopotential", "u": "u_component_of_wind",
         "v": "v_component_of_wind", "t": "temperature", "q": "specific_humidity"}
STATIC = {"z": "geopotential_at_surface", "slt": "soil_type", "lsm": "land_sea_mask"}

# %% [2] Open ERA5 (WeatherBench 2, public bucket, no account needed)
ds = xr.open_zarr(ERA5_PATH, storage_options={"token": "anon"})
LEVELS = tuple(int(l) for l in ds.level.values)   # 50 ... 1000 hPa, 13 levels
LAT = ds.latitude.values.astype(np.float32)        # 90 -> -90 (what Aurora expects)
LON = ds.longitude.values.astype(np.float32)       # 0 -> 359.75
static = {k: torch.from_numpy(ds[v].values.astype(np.float32)) for k, v in STATIC.items()}


def load_state(t):
    """Full 0.25 deg atmospheric state at time t (about 290 MB)."""
    sub = ds[list(SURF.values()) + list(ATMOS.values())].sel(time=t).load()
    return {"surf": {k: sub[v].values.astype(np.float32) for k, v in SURF.items()},
            "atmos": {k: sub[v].values.astype(np.float32) for k, v in ATMOS.items()}}


def make_batch(prev, curr, t0, pert=None):
    """Aurora batch from the states at t0-6h and t0, optionally perturbed.
    The same perturbation is added to both input times."""
    def two(kind, k):
        a, b = prev[kind][k], curr[kind][k]
        if pert is not None:
            a, b = a + pert[kind][k], b + pert[kind][k]
            if k == "q":                      # humidity cannot be negative
                a, b = np.maximum(a, 0), np.maximum(b, 0)
        return torch.from_numpy(np.stack([a, b])[None].astype(np.float32))

    return Batch(
        surf_vars={k: two("surf", k) for k in SURF},
        static_vars=static,
        atmos_vars={k: two("atmos", k) for k in ATMOS},
        metadata=Metadata(lat=torch.from_numpy(LAT), lon=torch.from_numpy(LON),
                          time=(pd.Timestamp(t0).to_pydatetime(),),
                          atmos_levels=LEVELS),
    )

# %% [3] Perturbations (amplitude-matched)
def target_rms(curr):
    out = {"surf": {}, "atmos": {}}
    for k, x in curr["surf"].items():
        out["surf"][k] = ALPHA * x.std()
    for k, x in curr["atmos"].items():
        out["atmos"][k] = ALPHA * x.std(axis=(1, 2), keepdims=True)   # per level
    return out


def gaussian_pert(curr, rng):
    """Spatially white Gaussian noise with RMS = target."""
    tgt = target_rms(curr)
    return {kind: {k: (rng.standard_normal(curr[kind][k].shape, dtype=np.float32)
                       * tgt[kind][k]).astype(np.float32)
                   for k in curr[kind]} for kind in curr}


def structured_pert(curr, pool, i, j, sign):
    """Difference of two past ERA5 states, rescaled to RMS = target.
    Keeps realistic spatial and cross-variable structure."""
    tgt = target_rms(curr)
    out = {"surf": {}, "atmos": {}}
    for kind in ("surf", "atmos"):
        for k in curr[kind]:
            d = pool[i][kind][k] - pool[j][kind][k]
            if kind == "surf":
                rms = np.sqrt((d ** 2).mean())
            else:
                rms = np.sqrt((d ** 2).mean(axis=(1, 2), keepdims=True))
            out[kind][k] = (sign * d * tgt[kind][k] / rms).astype(np.float32)
    return out

# %% [4] Load the frozen model (weights are never changed)
model = AuroraSmallPretrained()
model.load_checkpoint("microsoft/aurora", "aurora-0.25-small-pretrained.ckpt")
model.eval().to("cuda")


def run(batch, steps):
    """Roll out Aurora; keep only the scored fields on the 1.5 deg grid."""
    out = []
    with torch.inference_mode():
        for pred in rollout(model, batch, steps=steps):
            lv = list(pred.metadata.atmos_levels)
            out.append(np.stack([
                pred.atmos_vars[k][0, 0, lv.index(l), ::COARSE, ::COARSE].float().cpu().numpy()
                for k, l, _ in EVAL_VARS]))
    # Aurora returns 720 latitude rows (it drops the last row of the 721-row input),
    # so take exactly as many latitudes as the output has.
    nlat = pred.atmos_vars["z"].shape[-2]
    lat_c = pred.metadata.lat.cpu().numpy()[:nlat][::COARSE]
    lon_c = pred.metadata.lon.cpu().numpy()[::COARSE]
    torch.cuda.empty_cache()
    return np.stack(out), lat_c, lon_c        # (steps, vars, lat, lon)


def load_truth(t0, lat_c, lon_c, steps):
    times = [t0 + pd.Timedelta(hours=6 * (s + 1)) for s in range(steps)]
    truth, init = [], []
    for _, l, name in EVAL_VARS:
        da = ds[name].sel(level=l).sel(latitude=lat_c, longitude=lon_c, method="nearest")
        truth.append(da.sel(time=times).values)
        init.append(da.sel(time=t0).values)
    return (np.stack(truth, axis=1).astype(np.float32),     # (steps, vars, lat, lon)
            np.stack(init).astype(np.float32))               # (vars, lat, lon)

# %% [5] Scores
def lat_weights(lat_c):
    w = np.cos(np.deg2rad(lat_c))
    return (w / w.mean())[:, None]


def wmean(x, w):
    return (x * w).mean(axis=(-2, -1))


def rmse(f, y, w):
    return np.sqrt(wmean((f - y) ** 2, w))


def ens_metrics(ens, y, w):
    """ens: (M, steps, vars, lat, lon). Returns arrays of shape (steps, vars)."""
    M = ens.shape[0]
    mean = ens.mean(0)
    err = rmse(mean, y, w)
    spread = np.sqrt(wmean(ens.var(0, ddof=1), w))
    ssr = np.sqrt((M + 1) / M) * spread / err          # finite-ensemble correction
    skill = np.abs(ens - y[None]).mean(0)
    pair = np.zeros_like(y)
    for m in range(M):
        pair += np.abs(ens[m][None] - ens).sum(0)
    crps = wmean(skill - pair / (2 * M * (M - 1)), w)  # fair CRPS
    return {"rmse": err, "spread": spread, "ssr": ssr, "crps": crps}


def europe_idx(lat_c, lon_c):
    """Europe (35-75N, 12.5W-42.5E), every 2nd point = 3 deg, about 260 points."""
    li = np.where((lat_c >= 35) & (lat_c <= 75))[0][::2]
    lon_w = ((lon_c + 180) % 360) - 180
    lj = np.where((lon_w >= -12.5) & (lon_w <= 42.5))[0][::2]
    return li, lj


def variogram_score(x, y, p=VS_P):
    """x: (M, N) ensemble at N points, y: (N,) truth. Lower is better."""
    dx = (np.abs(x[:, :, None] - x[:, None, :]) ** p).mean(0)
    dy = np.abs(y[:, None] - y[None, :]) ** p
    iu = np.triu_indices(len(y), 1)
    return ((dy - dx)[iu] ** 2).sum()


def vs_metrics(ens, y, li, lj, rng, n_shuffle=5):
    """VS of the ensemble, and VS after shuffling members independently at each
    point (keeps each point's distribution, destroys spatial structure)."""
    x = ens[:, :, :, li][:, :, :, :, lj]
    M, S, V = x.shape[:3]
    x = x.reshape(M, S, V, -1)
    yy = y[:, :, li][:, :, :, lj].reshape(S, V, -1)
    vs, vsh = np.zeros((S, V)), np.zeros((S, V))
    for s in range(S):
        for v in range(V):
            vs[s, v] = variogram_score(x[:, s, v], yy[s, v])
            vsh[s, v] = np.mean([variogram_score(rng.permuted(x[:, s, v], axis=0), yy[s, v])
                                 for _ in range(n_shuffle)])
    return vs, vsh

# %% [6] Timing test: how long does one forecast take?
t0 = TEST_DATES[0]
_prev, _curr = load_state(t0 - pd.Timedelta(hours=6)), load_state(t0)
tic = time.time()
_ = run(make_batch(_prev, _curr, t0), steps=STEPS)
sec = time.time() - tic
print(f"One {STEPS}-step rollout: {sec:.0f} s")
print(f"Estimated time per start date (1 + 2 x {N_MEMBERS} runs): {sec * (1 + 2 * N_MEMBERS) / 60:.0f} min")
print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
del _prev, _curr

# %% [7] Load the pool of past states for structured perturbations (~1.7 GB RAM)
pool = [load_state(t) for t in POOL_DATES]
PAIRS = list(itertools.combinations(range(len(pool)), 2))   # 15 distinct pairs


def run_date(t0, n_members=N_MEMBERS, steps=STEPS, save_fields=False, tag="test"):
    t0 = pd.Timestamp(t0)
    out_file = f"{OUT_DIR}/{tag}_{t0:%Y%m%d}_a{ALPHA}.npz"
    if os.path.exists(out_file):
        print("skip (done):", out_file)
        return out_file
    rng = np.random.default_rng(SEED + int(t0.strftime("%Y%m%d")))
    prev, curr = load_state(t0 - pd.Timedelta(hours=6)), load_state(t0)

    det, lat_c, lon_c = run(make_batch(prev, curr, t0), steps)
    y, y0 = load_truth(t0, lat_c, lon_c, steps)
    w = lat_weights(lat_c)
    li, lj = europe_idx(lat_c, lon_c)
    res = {"det_rmse": rmse(det, y, w),
           "persist_rmse": rmse(np.broadcast_to(y0, y.shape), y, w)}

    pair_ids = rng.choice(len(PAIRS), size=n_members, replace=False)
    for method in ("gauss", "struct"):
        members = []
        for m in range(n_members):
            if method == "gauss":
                pert = gaussian_pert(curr, rng)
            else:
                i, j = PAIRS[pair_ids[m]]
                pert = structured_pert(curr, pool, i, j, sign=rng.choice([-1, 1]))
            members.append(run(make_batch(prev, curr, t0, pert), steps)[0])
            print(f"{t0:%Y-%m-%d} {method} member {m + 1}/{n_members}")
        ens = np.stack(members)
        for k, v in ens_metrics(ens, y, w).items():
            res[f"{method}_{k}"] = v
        res[f"{method}_vs"], res[f"{method}_vs_shuffled"] = vs_metrics(ens, y, li, lj, rng)
        if save_fields:
            res[f"{method}_fields"] = ens.astype(np.float16)
    if save_fields:
        res.update(truth=y, lat=lat_c, lon=lon_c)
    np.savez_compressed(out_file, **res)
    print("saved", out_file)
    return out_file

# %% [8] Development: pick ALPHA on dev dates only (short runs, 4 members)
dev_ssr = {}
for a in [0.02, 0.05, 0.1]:
    ALPHA = a
    ssr = []
    for t in DEV_DATES:
        r = np.load(run_date(t, n_members=4, steps=8, tag="dev"))
        ssr.append([r["gauss_ssr"][-1], r["struct_ssr"][-1]])   # SSR at 48 h
    dev_ssr[a] = np.mean(ssr, axis=0)
    print(f"ALPHA={a}: SSR at 48 h (gauss, struct, per var) =\n{dev_ssr[a]}")
ALPHA = min(dev_ssr, key=lambda a: np.abs(dev_ssr[a].mean() - 1))
print("Chosen ALPHA:", ALPHA)

# %% [9] Test experiment (resumable: finished dates are skipped)
# Reduced for time on a free T4: 3-day forecasts (12 steps), first 4 test dates.
STEPS = 12
TEST_DATES = TEST_DATES[:4]
for n, t in enumerate(TEST_DATES):
    run_date(t, steps=STEPS, save_fields=(n == 0))

# %% [10] Aggregate results over test dates and make poster figures
files = sorted(glob.glob(f"{OUT_DIR}/test_*_a{ALPHA}.npz"))
R = [np.load(f) for f in files]
keys = [k for k in R[0].files if not k.endswith("fields") and k not in ("truth", "lat", "lon")]
mean = {k: np.mean([r[k] for r in R], 0) for k in keys}
se = {k: np.std([r[k] for r in R], 0) / np.sqrt(len(R)) for k in keys}
lead = 6 * np.arange(1, STEPS + 1)
names = ["Z500", "Q850"]
print(f"{len(R)} test dates")

fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for v in range(2):
    ax = axes[v, 0]
    for k, lab in [("persist_rmse", "Persistence"), ("det_rmse", "Aurora-S (unperturbed)"),
                   ("gauss_rmse", "Gaussian ens. mean"), ("struct_rmse", "Structured ens. mean")]:
        ax.plot(lead, mean[k][:, v], label=lab)
    ax.set_title(f"{names[v]} RMSE")
    ax = axes[v, 1]
    for k, lab in [("gauss_crps", "Gaussian"), ("struct_crps", "Structured")]:
        ax.errorbar(lead, mean[k][:, v], yerr=se[k][:, v], label=lab, capsize=2)
    ax.set_title(f"{names[v]} CRPS (lower = better)")
    ax = axes[v, 2]
    for k, lab in [("gauss_ssr", "Gaussian"), ("struct_ssr", "Structured")]:
        ax.errorbar(lead, mean[k][:, v], yerr=se[k][:, v], label=lab, capsize=2)
    ax.axhline(1, color="k", ls="--", lw=1)
    ax.set_title(f"{names[v]} spread-skill ratio (1 = ideal)")
    ax = axes[v, 3]
    for k, lab in [("gauss", "Gaussian"), ("struct", "Structured")]:
        # positive = real spatial structure helps (shuffled ensemble scores worse)
        gain = 100 * (mean[f"{k}_vs_shuffled"][:, v] - mean[f"{k}_vs"][:, v]) / mean[f"{k}_vs_shuffled"][:, v]
        ax.plot(lead, gain, label=lab)
    ax.axhline(0, color="k", ls="--", lw=1)
    ax.set_title(f"{names[v]} VS gain from spatial structure (%)")
for ax in axes.flat:
    ax.set_xlabel("Lead time (h)")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/results.png", dpi=200)
plt.show()

# Summary table for the poster
rows = []
for h in (24, 48, 72):
    s = h // 6 - 1
    for v in range(2):
        rows.append({"lead_h": h, "var": names[v],
                     "persist_rmse": mean["persist_rmse"][s, v], "det_rmse": mean["det_rmse"][s, v],
                     "gauss_crps": mean["gauss_crps"][s, v], "struct_crps": mean["struct_crps"][s, v],
                     "gauss_ssr": mean["gauss_ssr"][s, v], "struct_ssr": mean["struct_ssr"][s, v],
                     "gauss_vs": mean["gauss_vs"][s, v], "struct_vs": mean["struct_vs"][s, v]})
table = pd.DataFrame(rows)
table.to_csv(f"{OUT_DIR}/summary.csv", index=False)
print(table.round(4).to_string())

# %% [11] Map: ensemble spread of Z500 at day 3 for the first test date
r = np.load(sorted(glob.glob(f"{OUT_DIR}/test_*_a{ALPHA}.npz"))[0])
s = 72 // 6 - 1
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for ax, k, lab in zip(axes, ("gauss", "struct"), ("Gaussian", "Structured")):
    spread = r[f"{k}_fields"][:, s, 0].astype(np.float32).std(0)
    im = ax.imshow(spread, extent=[0, 360, -90, 90], cmap="viridis", vmin=0, vmax=1400)   # same scale for both
    ax.set_title(f"{lab}: Z500 ensemble spread at 72 h")
    plt.colorbar(im, ax=ax, shrink=0.8)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/spread_map.png", dpi=200)
plt.show()
