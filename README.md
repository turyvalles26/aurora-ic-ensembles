# Initial-Condition Ensembles for Aurora Without Retraining

**Arturo Valles · Daniel Ramos** — Final project, AI for Science (Fall 2026, Instructor: Nan Jiang)

**Main finding:** frozen Aurora erases random (Gaussian) noise added to its starting weather, but follows realistic, weather-shaped perturbations. Only the realistic ones give a useful uncertainty estimate.

![Poster](poster/poster_preview.png)

## The paper

Bodnar et al., *A Foundation Model for the Earth System*, Nature 641, 1180–1187 (2025).
Aurora is a 1.3B-parameter foundation model for weather and Earth-system forecasting. It matches or beats operational physics-based forecasts at a fraction of the compute. Its published weather results are single (deterministic) forecasts with no uncertainty estimate.

## What we reproduce and extend

- **Reproduced:** Aurora's forecast skill on real ERA5 data, compared against a persistence baseline ("the weather does not change").
- **Extension:** can we get an ensemble (many forecasts that show uncertainty) from Aurora **without retraining**, just by perturbing its initial conditions? And does the *shape* of the perturbation matter?
  - **Gaussian:** independent random noise at every grid point.
  - **Structured:** the difference between two real past ERA5 states (random field perturbations, Magnusson et al. 2009).
  - Both are scaled to the **same size**, so only their spatial structure differs.

## Repository layout

```
code/      aurora_ic_ensembles.py   full pipeline (Colab, cell by cell)
           make_poster.py           builds the poster PDF from the saved results
data/      how to get the data (nothing to download by hand)
results/   result files (.npz), figures (.png) and summary.csv
poster/    poster.pdf
report/    2-page report (PDF)
```

## Implementation

| | |
|---|---|
| Model | Aurora 0.25° Small Pretrained (`AuroraSmallPretrained`), weights frozen, `microsoft-aurora` 2.0.1 |
| Data | ERA5 from WeatherBench 2 (`gs://weatherbench2/datasets/era5/...1440x721...zarr`), 0.25°, 13 pressure levels |
| Ensembles | 10 members per method per start date |
| Perturbation size | α = 0.1 × each field's spatial std (per variable and level), chosen on 2 dev dates in 2021 from {0.02, 0.05, 0.1} |
| Test set | 4 start dates, 1–13 Jan 2022 (00 UTC), 72-hour forecasts (12 × 6 h steps) |
| Scored variables | Z500 (geopotential at 500 hPa), Q850 (specific humidity at 850 hPa), on a 1.5° grid, latitude-weighted |
| Metrics | RMSE, fair CRPS, spread-skill ratio (SSR, 1 = ideal), variogram score (p = 0.5) + shuffle test over Europe |
| Baselines | Unperturbed Aurora-S, persistence |
| Compute | Free Google Colab Tesla T4 (15 GB). One 20-step forecast: 95 s, 10.5 GB peak. Full test run: about 1.5 h |

**Changes from the paper and our proposal**
- Small Aurora-S checkpoint instead of the full model: the full model needs ~40 GB of GPU memory, and our A100 quota request was denied. Microsoft recommends Aurora-S for debugging, so absolute skill is below the paper's.
- 3-day forecasts and 4 test dates (proposal: 15 days, 28 dates), due to time and GPU limits.
- Structured perturbations from ERA5 state differences instead of IFS ensemble members, because WeatherBench 2's IFS ensemble stores only 3 pressure levels and Aurora needs 13.
- Xaurora cited for context, not rerun.

## How to reproduce

1. Open Google Colab, choose **Runtime → Change runtime type → T4 GPU**.
2. Install: `pip install microsoft-aurora gcsfs zarr` and mount Google Drive (results are saved there).
3. Paste each `# %%` block of `code/aurora_ic_ensembles.py` into its own cell and run them in order:
   - blocks 1–5 set up data, perturbations, model and scores;
   - block 6 is a timing test; block 7 loads the structured-perturbation pool;
   - block 8 picks α on dev dates (~40 min); block 9 runs the test dates (~1.5 h, resumable);
   - blocks 10–11 make the figures and `summary.csv`.
4. Optional: run `code/make_poster.py` in the same session to build `poster.pdf`.

If you hit `CUDA out of memory`, run `os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"` in a cell before anything else and restart.

## Results

All numbers are means over the 4 test dates (see `results/summary.csv`).

- **Reproduction:** Aurora-S beats persistence on Z500 RMSE by 10× at 24 h and 5× at 72 h. The paper's full Aurora is more accurate than our small checkpoint, so we compare against persistence rather than the paper's absolute numbers.
- **Gaussian noise is erased:** spread-skill falls from ~0.9 at 6 h to 0.21 (Z500) and 0.32 (Q850) at 72 h; the Gaussian ensemble mean is essentially the unperturbed forecast.
- **Structured perturbations persist:** Z500 spread-skill falls from 3.1 (too much spread) at 6 h to 1.16 at 72 h; Q850 settles at 0.75. Spread grows in the mid-latitude storm tracks.
- **CRPS:** structured is better for Q850 at every lead time (15% at 72 h). For Z500, Gaussian is better before ~48 h and structured after.
- **Spatial structure:** structured ensembles' spatial patterns improve the Z500 variogram score by 7–26% over a shuffled ensemble; Gaussian ≈ 0%. Q850 is inconclusive.

| Figure | File |
|---|---|
| Error, CRPS, spread-skill, variogram gain vs. lead time | `results/results.png` |
| Z500 ensemble spread at 72 h, both methods, same scale | `results/spread_map.png` |

## Conclusion

You can get an uncertainty estimate from a frozen Aurora for free, but only with realistic, weather-shaped perturbations: Aurora filters out random noise. This agrees with earlier findings on Pangu-Weather (Bülte et al. 2025) and extends them to Aurora with amplitude-matched perturbations and spatial scoring. One perturbation size does not fit every variable and lead time: structured perturbations start over-dispersed for Z500 and under-dispersed for Q850. This is a pilot (4 dates, 3 days, small model); next steps are more dates and seasons, longer forecasts, the full Aurora model, per-variable perturbation sizes, and a comparison with Xaurora.

## References

1. C. Bodnar et al. A foundation model for the Earth system. *Nature* 641, 1180–1187 (2025).
2. E. Walt et al. Xaurora: Generative weather forecasting with denoising stochastic interpolants from a foundation model prior (2026).
3. C. Bülte, N. Horat, J. Quinting, S. Lerch. Uncertainty quantification for data-driven weather models. *Artificial Intelligence for the Earth Systems* (2025).
4. R. Almeida et al. On the predictive skill of AI-based weather models for extreme events using uncertainty quantification. *AIES* (2026).
5. L. J. Howard, E. A. Barnes. Do AI forecast ensembles sample the correct conditional distribution? arXiv:2608.08954 (2026).
6. S. Rasp et al. WeatherBench 2: A benchmark for the next generation of data-driven global weather models (2024).
7. L. Magnusson, J. Nycander, E. Källén. Flow-dependent versus flow-independent initial perturbations for ensemble prediction. *Tellus A* 61, 194–209 (2009).
8. M. Scheuerer, T. M. Hamill. Variogram-based proper scoring rules for probabilistic forecasts of multivariate quantities. *Monthly Weather Review* 143, 1321–1334 (2015).

## Acknowledgements

Final project for AI for Science, Fall 2026 (Instructor: Nan Jiang). Aurora model and code by Microsoft Research (MIT license); ERA5 data from ECMWF/Copernicus via Google's WeatherBench 2; compute from Google Colab.
