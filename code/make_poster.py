# POSTER: builds the 36x24 in poster PDF from the saved results.
# Run in the same Colab session, after blocks 1-11 of aurora_ic_ensembles.py.
# Every number on the poster is computed from your test_*.npz files.
import glob, textwrap
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

GITHUB_URL = "github.com/turyvalles26/aurora-ic-ensembles"
ALPHA = 0.1                                               # the size block 8 chose
COURSE = "AI for Science, Fall 2026"

mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42,          # embedded TrueType fonts
                     "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix", "axes.spines.top": False,
                     "axes.spines.right": False})

# ---------- load results ----------
files = sorted(glob.glob(f"{OUT_DIR}/test_*_a{ALPHA}.npz"))
R = [np.load(f) for f in files]
K = [k for k in R[0].files if not k.endswith("fields") and k not in ("truth", "lat", "lon")]
M = {k: np.mean([r[k] for r in R], 0) for k in K}
SE = {k: np.std([r[k] for r in R], 0) / np.sqrt(len(R)) for k in K}
nsteps = M["det_rmse"].shape[0]
lead = 6 * np.arange(1, nsteps + 1)
Z, Q = 0, 1
G9 = 9.80665                                   # Z500 m2/s2 -> metres
first = [r for r in R if "gauss_fields" in r.files][0]

# ---------- numbers used in the text (computed, not typed) ----------
i24, iL = 24 // 6 - 1, nsteps - 1
H = int(lead[iL])
ratio24 = M["persist_rmse"][i24, Z] / M["det_rmse"][i24, Z]
ratioL = M["persist_rmse"][iL, Z] / M["det_rmse"][iL, Z]
g_ssrZ, s_ssrZ = M["gauss_ssr"][iL, Z], M["struct_ssr"][iL, Z]
g_ssrQ, s_ssrQ = M["gauss_ssr"][iL, Q], M["struct_ssr"][iL, Q]
s_ssrZ0 = M["struct_ssr"][0, Z]
q_gain = 100 * (M["gauss_crps"][iL, Q] - M["struct_crps"][iL, Q]) / M["gauss_crps"][iL, Q]
z_gain = 100 * (M["gauss_crps"][iL, Z] - M["struct_crps"][iL, Z]) / M["gauss_crps"][iL, Z]
better = M["struct_crps"][:, Z] < M["gauss_crps"][:, Z]
cross = int(lead[np.argmax(better)]) if better.any() else None
vs = 100 * (M["struct_vs_shuffled"][:, Z] - M["struct_vs"][:, Z]) / M["struct_vs_shuffled"][:, Z]

# ---------- style ----------
NAVY, INK, QUIET, BG = "#111111", "#111111", "#444444", "#F2F2F2"
CG, CS, CA, CP = "#5B8DB8", "#D1452B", "#111111", "#A0A0A0"   # baseline blue, OUR highlight red
LS = {"gauss": dict(ls="-", marker="s"), "struct": dict(ls="-", marker="o")}   # Gaussian, Structured, Aurora, persistence
BODY, SMALL, HEAD = 26, 24, 38

fig = plt.figure(figsize=(36, 24), facecolor="white")

def section(x, y, w, h, title):
    fig.text(x + 0.004, y + h - 0.020, title, color=INK, fontsize=HEAD, fontweight="bold", va="center")
    fig.add_artist(plt.Line2D([x, x + w], [y + h - 0.040] * 2, transform=fig.transFigure,
                              color=INK, lw=2.5))

def bullets(x, y, items, width=48, size=BODY, gap=0.008, color=INK):
    """Write bullet points top-down from y; returns the y below the last one."""
    lh = size / 72 / 24 * 1.32          # line height as figure fraction
    for it in items:
        bold, rest = (it.split("|", 1) + [""])[:2] if "|" in it else ("", it)
        lines = textwrap.wrap((bold + " " + rest).strip(), width)
        fig.text(x, y, "•", fontsize=size, color=NAVY, va="top", fontweight="bold")
        for j, ln in enumerate(lines):
            if j == 0 and bold:
                t = fig.text(x + 0.012, y, bold, fontsize=size, va="top", fontweight="bold", color=color)
                fig.canvas.draw_idle()
                bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
                fig.text(x + 0.012 + bb.width / fig.bbox.width + 0.003, y, ln[len(bold):].strip(),
                         fontsize=size, va="top", color=color)
            else:
                fig.text(x + 0.012, y, ln, fontsize=size, va="top", color=color)
            y -= lh
        y -= gap
    return y

def style(ax, title, ylabel):
    ax.set_title(title, fontsize=26, fontweight="bold", loc="left", pad=12, color=INK)
    ax.set_ylabel(ylabel, fontsize=22)
    ax.set_xlabel("Lead time (hours)", fontsize=22)
    ax.tick_params(labelsize=20)
    ax.set_xticks([l for l in lead if l % 12 == 0])
    ax.grid(alpha=0.3)
    ax.set_facecolor("white")

# ---------- header ----------
fig.add_artist(plt.Rectangle((0, 0.885), 1, 0.115, transform=fig.transFigure, fc=NAVY, ec="none"))
fig.text(0.5, 0.958, "Can Aurora Tell Us How Sure It Is — Without Retraining?",
         ha="center", va="center", fontsize=74, fontweight="bold", color="white")
fig.text(0.5, 0.913, f"Arturo Valles · Daniel Ramos   |   {COURSE}   |   Paper: Bodnar et al., "
         "Nature 2025 (Aurora)   |   " + GITHUB_URL,
         ha="center", va="center", fontsize=28, color="#DDDDDD")

# ---------- headline banner ----------
fig.add_artist(FancyBboxPatch((0.012, 0.815), 0.976, 0.058, boxstyle="round,pad=0,rounding_size=0.008",
                              transform=fig.transFigure, fc="#FDF1EE", ec=CS, lw=3))
fig.text(0.5, 0.844, "Main finding:  Aurora erases random noise, but follows realistic, weather-shaped nudges",
         ha="center", va="center", fontsize=42, fontweight="bold", color=INK)

# ================= LEFT COLUMN =================
L, LW = 0.012, 0.300
section(L, 0.475, LW, 0.325, "1. Motivation")
bullets(L + 0.010, 0.745, [
    "Why it matters:|“40% chance of rain” = run the forecast many times with tiny changes "
    "and count. That is an ensemble.",
    "The problem:|AI models like Aurora are fast and accurate, but give ONE answer, no “how sure.”",
    "Expensive fix:|retrain the model (e.g. Xaurora).",
    "Our goal:|a free ensemble from frozen Aurora by nudging its starting weather. "
    "Does the nudge’s shape matter?",
    "Reproduced:|Aurora’s forecast skill on real ERA5.",
], width=56)

section(L, 0.025, LW, 0.435, "2. Method")
# flow diagram
def node(x, y, w, h, txt, fc="white", ec=NAVY, bold=False, size=22):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.006",
                                  transform=fig.transFigure, fc=fc, ec=ec, lw=2.5))
    fig.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=size,
             fontweight="bold" if bold else "normal", color=INK, linespacing=1.15)
def arrow(x0, y0, x1, y1):
    fig.add_artist(FancyArrowPatch((x0, y0), (x1, y1), transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=28, lw=2.5, color=NAVY))
ny = 0.338
node(L + 0.008, ny, 0.056, 0.050, "Real\nweather\n(ERA5)")
node(L + 0.080, ny + 0.034, 0.088, 0.040, "+ random static\n(Gaussian)", fc="#EEF3F8", ec=CG, size=21)
node(L + 0.080, ny - 0.024, 0.088, 0.040, "+ weather-shaped\n(Structured)", fc="#FDF1EE", ec=CS, size=21)
node(L + 0.182, ny, 0.050, 0.050, "Aurora-S\nfrozen\n×10", fc=NAVY, ec=NAVY, bold=True)
fig.texts[-1].set_color("white")
node(L + 0.244, ny, 0.050, 0.050, "Score vs.\nreal\nweather")
arrow(L + 0.064, ny + 0.030, L + 0.080, ny + 0.054)
arrow(L + 0.064, ny + 0.020, L + 0.080, ny - 0.004)
arrow(L + 0.168, ny + 0.054, L + 0.182, ny + 0.032)
arrow(L + 0.168, ny - 0.004, L + 0.182, ny + 0.018)
arrow(L + 0.232, ny + 0.025, L + 0.244, ny + 0.025)
bullets(L + 0.010, 0.300, [
    "Same size:|both nudges scaled to equal strength, so only their shape differs "
    "(size tuned on 2021 dates, tested on 2022).",
    f"Setup:|{len(R)} start dates (Jan 2022), {H}-hour forecasts, 10 forecasts per method, "
    "global 0.25°, free Colab T4 GPU.",
    "Scores:|error (RMSE), CRPS, spread-skill ratio (1 = ideal), variogram score.",
    "Changes from paper:|small Aurora-S model (15 GB GPU), shorter forecasts, "
    "fewer dates; structured nudges from past ERA5 maps.",
], width=57, size=24)

# ================= MIDDLE COLUMN =================
C, CW = 0.324, 0.352
section(C, 0.025, CW, 0.775, "3. Key Result")
# spread maps
fz = first
s_idx = iL
lat, lon = fz["lat"], fz["lon"]
maps = {k: fz[f"{k}_fields"][:, s_idx, Z].astype(np.float32).std(0) / G9 for k in ("gauss", "struct")}
shift = len(lon) // 2
vmax = float(np.percentile(maps["struct"], 99.5))
try:
    lsm = static["lsm"].numpy()[:-1:COARSE, ::COARSE][: len(lat), : len(lon)]
except Exception:
    lsm = None
for j, (k, lab, col) in enumerate([("gauss", "Random static (Gaussian)", CG),
                                    ("struct", "Weather-shaped (Structured)", CS)]):
    ax = fig.add_axes([C + 0.022, 0.565 - j * 0.205, CW - 0.06, 0.160])
    im = ax.imshow(np.roll(maps[k], shift, axis=1), extent=[-180, 180, lat.min(), lat.max()],
                   cmap="YlOrRd", vmin=0, vmax=vmax, aspect="auto")
    if lsm is not None:
        ax.contour(np.linspace(-180, 180, len(lon)), lat, np.roll(lsm, shift, axis=1), [0.5],
                   colors="#555555", linewidths=1.0)
    ax.set_title(lab, fontsize=26, fontweight="bold", color=col, loc="left", pad=10)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#888")
cax = fig.add_axes([C + CW - 0.032, 0.360, 0.008, 0.365])
cb = fig.colorbar(im, cax=cax)
cb.ax.tick_params(labelsize=20)
cb.set_label("Spread between the 10 forecasts (m)", fontsize=22)
fig.text(C + 0.012, 0.338, f"Figure 1. Z500 spread at {H} h (start {files[0][-17:-9]}), same scale.", fontsize=SMALL, style="italic", color=QUIET, va="top")
bullets(C + 0.012, 0.306, [
    f"Same nudge size going in. After {H} h, random static has almost vanished: "
    "Aurora treats it as fake and erases it.",
    "Weather-shaped nudges grow where storms form (mid-latitude storm tracks) "
    "and stay small in the calm tropics — where real uncertainty lives.",
], width=68)
# SSR panels
for j, (v, nm) in enumerate([(Z, "Pressure pattern (Z500)"), (Q, "Humidity (Q850)")]):
    ax = fig.add_axes([C + 0.030 + j * 0.170, 0.078, 0.135, 0.100])
    ax.axhline(1, color=INK, ls="--", lw=2)
    for k, col, lab in [("gauss", CG, "Gaussian"), ("struct", CS, "Structured")]:
        ax.errorbar(lead, M[f"{k}_ssr"][:, v], yerr=SE[f"{k}_ssr"][:, v], color=col, lw=4,
                    capsize=4, label=lab, ms=10, **LS[k])
    style(ax, nm, "Spread / error")
    if j == 0:
        ax.legend(fontsize=20, frameon=False)
fig.text(C + 0.012, 0.032, "Figure 2. Spread ÷ error; 1 = honest, below 1 = overconfident.", fontsize=SMALL, style="italic", color=QUIET)

# ================= RIGHT COLUMN =================
Rx, RW = 0.688, 0.300
section(Rx, 0.505, RW, 0.295, "4. Supporting Results")
ax = fig.add_axes([Rx + 0.030, 0.585, 0.115, 0.145])
ax.plot(lead, M["persist_rmse"][:, Z] / G9, color=CP, lw=4, ls="--", label="Persistence")
ax.plot(lead, M["det_rmse"][:, Z] / G9, color=CA, lw=4, label="Aurora-S")
style(ax, "Reproduction: error", "Z500 RMSE (m)")
ax.legend(fontsize=20, frameon=False)
ax = fig.add_axes([Rx + 0.172, 0.585, 0.115, 0.145])
for k, col, lab in [("gauss", CG, "Gaussian"), ("struct", CS, "Structured")]:
    ax.errorbar(lead, M[f"{k}_crps"][:, Q] * 1000, yerr=SE[f"{k}_crps"][:, Q] * 1000, color=col,
                lw=4, capsize=4, label=lab, ms=10, **LS[k])
style(ax, "Humidity CRPS", "Q850 CRPS (g/kg)")
ax.legend(fontsize=20, frameon=False)
fig.text(Rx + 0.010, 0.525, "Figure 3. Left: vs. persistence. Right: lower = better.", fontsize=SMALL, style="italic", color=QUIET)

section(Rx, 0.025, RW, 0.465, "5. Conclusion & Next Steps")
z_txt = (f"for pressure (Z500), Gaussian is better early and structured after ~{cross} h."
         if cross else "for pressure (Z500), Gaussian stays slightly better.")
y = bullets(Rx + 0.010, 0.435, [
    f"Reproduced:|Aurora-S beats persistence {ratio24:.0f}× at 24 h and {ratioL:.0f}× at {H} h.",
    f"Random static fails:|spread-skill drops to {g_ssrZ:.2f} (Z500) and {g_ssrQ:.2f} (Q850).",
    f"Weather-shaped works:|spread-skill {s_ssrZ:.2f} (Z500) and {s_ssrQ:.2f} (Q850) at {H} h.",
    f"Accuracy:|structured {q_gain:.0f}% better CRPS for humidity at {H} h; " + z_txt,
    f"Unexpected:|structured starts too spread out (ratio {s_ssrZ0:.1f} at 6 h).",
], width=60, size=24)
fig.text(Rx + 0.010, y - 0.004, "Next steps", fontsize=28, fontweight="bold", color=NAVY, va="top")
bullets(Rx + 0.010, y - 0.038, [
    "More dates, longer forecasts, full Aurora, nudge size per variable, compare with Xaurora.",
], width=60, size=24)
fig.text(Rx + 0.010, 0.100, "References", fontsize=22, fontweight="bold", color=NAVY)
fig.text(Rx + 0.010, 0.090,
         "Bodnar et al., Nature 2025 (Aurora) · Walt et al. 2026 (Xaurora)\n"
         "Bülte et al., AIES 2025 · Rasp et al. 2024 (WeatherBench 2)\n"
         "Magnusson et al., Tellus 2009 (random field perturbations)",
         fontsize=20, color=QUIET, va="top", linespacing=1.4)

fig.savefig(f"{OUT_DIR}/poster.pdf")
fig.savefig(f"{OUT_DIR}/poster_preview.png", dpi=60)
print("Saved:", f"{OUT_DIR}/poster.pdf")
plt.show()
