# Data

No manual download is needed. The code streams ERA5 directly from Google's public WeatherBench 2 bucket (no account required):

```
gs://weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr
```

- Resolution: 0.25° (721 × 1440), 6-hourly, 13 pressure levels (50–1000 hPa)
- Used dates: dev 2021-01-05 and 2021-01-19; test 2022-01-01, -05, -09, -13; perturbation pool 2015–2020 (one January date per year)
- Aurora-S weights download automatically from Hugging Face (`microsoft/aurora`, `aurora-0.25-small-pretrained.ckpt`)

ERA5: Hersbach et al. (2020), Copernicus Climate Change Service. WeatherBench 2: Rasp et al. (2024).
