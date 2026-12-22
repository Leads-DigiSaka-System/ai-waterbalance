# Water availability (f) from a daily water balance

*Technical guide: method, settings and how to run it. For a plain-language explanation of the maps, see
the [README](../README.md).*

Every 14 days, this maps how much plant-available water is left in the root zone of cropland, on a
1 ha grid:

```
P + I − R − ET − D = ΔS          (precipitation, irrigation, runoff, evapotranspiration, drainage)
f = (S − WP) / (FC − WP)          (share of the root zone's available water still there)
```

| Status | Code | f at the end of the period |
|---|---|---|
| no data | −1 | not cropland, no soil data, outside the area |
| severe deficit | 1 | f < 0.25 (`severe_f`) |
| moderate deficit | 2 | 0.25 ≤ f < 1 − p |
| adequate | 3 | 1 − p ≤ f ≤ 1 |
| surplus | 4 | f > 1 (wetter than field capacity: draining / waterlogged) |
| dry soil (no active crop) | 5 | f < 1 − p where no crop is growing (growth stage no rice / pre-planting / harvested): soil too dry to plant, a delayed-planting signal |
| moist soil (no active crop) | 6 | 1 − p ≤ f ≤ 1 where no crop is growing |

Classes 5 and 6 need `growth_stage_dir`. Without stage maps, every cropland cell gets classes 1–4.

p is the crop's depletion fraction (FAO-56): stress starts at f < 0.8 for rice, < 0.45 for maize.

## Pipeline

```
Stage 1 — harmonize (harmonize.py), per tile, cached under work_dir/
  Earth Engine (ee.data.computePixels -> numpy -> xarray), every layer requested ON the 1 ha grid
  ├─ ESA WorldCover 10 m ── reduceResolution(mean) ──> crop_frac (share of class 40 per 1 ha cell)
  │                                                    crop_mask = crop_frac >= 0.5
  ├─ OpenLandMap sand/clay/OC 250 m ── bilinear ──> % -> fraction, OC (x5 g/kg) -> OM %
  │                                                 Saxton & Rawls -> θFC, θWP, θSAT per depth
  │                                                 integrate 0..Zr -> FC, WP, SAT, TAW (mm)
  │                                                 texture -> hydrologic group -> curve number
  ├─ ERA5-Land daily 0.1° ── bilinear ──> K -> °C, Pa -> kPa, J m-2 -> MJ m-2, u10/v10 -> u2,
  │                                       m -> mm  =>  FAO-56 Penman-Monteith ET0 (mm/day)
  └─ GPM IMERG V07 half-hourly 0.1° ── daily mean per UTC day (server) ── bilinear
                                      ──> mm/hr x 24 -> P (mm/day); Late-run days flagged
                                      provisional; days with no data yet use ERA5-Land P
                                      (precip_source='chirps': CHIRPS daily 0.05°, mm/day)

NIA service areas (irrigated.py): RIS / NIS polygons ── cell centre inside ──> service_area (0/1)
Irrigation check (irrigation='observed'), per period, last 30 days:
  Sentinel-1 VV < −18 dB (open water) / Sentinel-2 LSWI + 0.05 ≥ EVI ──> flooded
  Sentinel-2 max NDVI ≥ 0.5 and max LSWI ≥ 0.2 (Cloud Score+ masked) ──> green and moist
  service area AND (flooded OR green and moist) ──> irrigated this period

Rice growth stages (growth.py), from ai-cropgrowth: newest YYYY-MM-DD run folder on or before the
  period end ── 30 m stage maps ── mode ──> growth_stage per 1 ha cell ──> Kc per stage (optional)

Stage 2 — water balance (balance.py), per pixel per day
  irrigation (inside the service areas, or everywhere, or none) -> SCS-CN runoff -> infiltration (excess over saturation runs off)
  -> drainage above FC -> ETc = Ks·Kc·ET0 -> S, f
  per period: ΣP, ΣI, ΣR, ΣET, ΣD, ΔS, f at the end, min f, days in stress
```

### Tiling (staying under the computePixels limits)

computePixels refuses requests over ~48 MB. Each read is split two ways:

- **Space:** the area is cut into `tile_px` × `tile_px` tiles (default 128 px = 12.8 km). Tiles outside
  the area's boundary are never requested.
- **Time:** each tile's daily stack is requested in chunks of days sized so that
  days × variables × pixels × 4 bytes ≤ `max_request_mb` (32) and days × variables ≤
  `max_bands_per_request` (256).

A chunk that still fails with a size, memory or timeout error is halved and retried. Rate-limit and
server errors are retried with backoff. Tiles without cropland skip the daily data entirely. Raw
ERA5 variables are converted in 90-day chunks, so a tile keeps only P and ET0 in memory.

### Soil state between runs

The root-zone storage S at each period's end is saved per tile. The next 14-day run starts from it
and downloads only that period's 14 days. A tile with no saved state (the first run, or after a
model setting changed) is spun up over `spinup_days` (365) before the period, starting at field
capacity. Run periods in date order, or backfill with several labels in one call.

### Grid

- Default `EPSG:4326` with pixel edges at multiples of 100 m / 111 320 m per degree, the same global
  grid scheme as ai-cropgrowth. A pixel is 1 ha at the equator and about 0.97 ha at 15° N.
  Hectares in the summaries use each pixel's exact area.
- Set `crs` to a UTM code (Luzon/Visayas/Mindanao: `EPSG:32651`; Palawan west of 120° E:
  `EPSG:32650`) for pixels of exactly 1 ha.

## Irrigated areas (NIA service areas)

Cropland inside a National Irrigation Administration service area gets canal water, so treating it as
rainfed makes it look drier than it is. Point `irrigated_path` at the service-area polygons, for
example the folder of regional GeoPackages:

```
nia_services/
├── nia_ris_service_area_region_UPRIIS/nia_ris_service_area_region_UPRIIS.gpkg
├── nia_ris_service_area_region_MARIIS/nia_ris_service_area_region_MARIIS.gpkg
└── ...                                 (layer ris_service_area, MultiPolygon, EPSG:4326)
```

Every `.gpkg`, `.shp`, `.geojson` and `.fgb` file under the folder is read, reprojected to the grid CRS
and burned in per tile: a 1 ha cell is irrigated when its centre lies inside a service area.

| `irrigation` | Inside a service area | Outside |
|---|---|---|
| `observed` | irrigated in a period only if the satellites show the field wet or green (below) | rainfed |
| `service_area` | irrigated: refilled to field capacity whenever f < 1 − p | rainfed |
| `none` | rainfed (the polygons are only reported) | rainfed |
| `auto` | irrigated | irrigated |

Irrigated means: refilled to field capacity whenever f < 1 − p.

### How a cell is judged irrigated (`observed`)

A service area is where a system *can* deliver water. Whether it did depends on the season, the
canal schedule and where the cell sits along the canal. NIA's firmed-up (actually irrigated) area is
well below the service area, especially in the dry season. So for each period, `observed` checks the
last `evidence_days` (30) up to the period end with Earth Engine, with every 10 m layer averaged
onto the 1 ha cell:

| Code (`irr_evidence`) | Evidence | Irrigated? |
|---|---|---|
| 1 flooded | Sentinel-1 VV < `s1_water_db` (−18 dB, open water), or Sentinel-2 LSWI + 0.05 ≥ EVI (flooded paddy, Xiao et al. 2005), on ≥ `flood_frac_min` (30 %) of the cell at least once | yes |
| 2 green and moist | Sentinel-2 max NDVI ≥ 0.5 and max LSWI ≥ 0.2 (a canopy that is still taking up water) | yes |
| 0 dry / no evidence | clear Sentinel-2 views, but neither: fallow, bare, or a crop drying out | no: rainfed |
| 3 no observation | no clear Sentinel-2 view (Cloud Score+ `cs_cdf` < 0.6) and no flooding seen by Sentinel-1 | `evidence_unknown`: `irrigated` (trust the service area, default) or `rainfed` |
| −1 not checked | outside the service areas | no |

The logic: during a rainfall deficit, a rainfed field dries out. If a service-area field stays
flooded, or stays green with a moist canopy, the water came from the canal. Without `irrigated_path`,
`observed` checks every cropland cell, which also catches pump irrigation outside NIA systems.

Spin-up days (before the first period) use the service areas as they are. From then on, each
period's soil state carries over, so every period uses its own evidence. The evidence is cached under
`work_dir/evidence/` once its window is 5 days old.

With `service_area` or `observed`, the polygons and thresholds are part of the model. Replacing the
files (a different name or size), or changing a threshold, starts a new soil state, so the tiles are
spun up again.

## Rice growth stages (ai-cropgrowth)

Set `growth_stage_dir` to the folder holding ai-cropgrowth's dated run folders:

```
growth_stage/
├── 2026-11-16/                          the date the run's satellite data reaches
│   ├── rice_NUEVA_ECIJA_202610.tiff     int16 growth_stage, 30 m, one per province
│   ├── mosaic/rice_PHILIPPINES_202610.tiff
│   └── runs/
└── 2026-11-30/ ...
```

For each period, the newest folder dated on or before the period's last day is used. The national
mosaic is read when there is one, otherwise every province map. The 30 m stages are resampled to the
1 ha cells by the most common stage.

| Stage | Meaning | Kc (`use_stage_kc`) | Status classes |
|---|---|---|---|
| 0 | no rice cycle detected | 0.50 (bare soil) | 5 dry soil / 6 moist soil / 4 surplus |
| 1 | pre-planting / transplanting | 0.50 (bare soil) | 5 / 6 / 4 |
| 2 | vegetative | 1.10 | 1–4 (crop stress) |
| 3 | reproductive | 1.20 | 1–4 |
| 4 | ripening / maturity | 0.90 | 1–4 |
| 5 | harvested / post-harvest | 0.50 (bare soil) | 5 / 6 / 4 |
| −1 | no stage map covers the cell | crop preset | 1–4 |

A dry field with no crop growing is not crop stress. It means the soil is too dry to plant, which is
the delayed-planting signal. `active_stages` (default 2, 3, 4) sets which stages count as a crop in
the field.

The Kc values follow FAO-56 Table 12 for rice and can be changed with `stage_kc`, e.g.
`{3: 1.25}`. Spin-up days use the crop preset. Each period uses the stage maps of its own run folder.
The stage is reported even with `use_stage_kc=False`. `_by_stage.csv` gives cropland hectares per
stage and status class, for example to see how much rice is in deficit during the reproductive
stage.

## Outputs

`output_dir/<AOI>/<period>/`

| File | Content |
|---|---|
| `wa_<AOI>_<period>_status.tif` | int16 status class (table above) |
| `wa_<AOI>_<period>_balance.tif` | float32 bands: `f_end`, `f_min`, `stress_days`, `P`, `I`, `R`, `ET`, `D`, `dS`, `S_end`, `TAW`, `crop_frac`, `residual` (mm unless noted), `service_area` (1 inside an NIA service area), `irrigated` (1 = got water this period), `irr_evidence` (code above), `growth_stage`, `Kc` (used in the period) |
| `wa_<AOI>_<period>_summary.csv` | pixels, hectares, cropland hectares (also those in service areas, irrigated and rainfed) and share per class |
| `wa_<AOI>_<period>_by_stage.csv` | cropland hectares per growth stage × status class |
| `wa_<AOI>_<period>_stats.csv` | cropland-area-weighted mean of every band |
| `wa_<AOI>_<period>_run.json` | settings, tiles, failures, `precip_from_era5_days`, `provisional`, cropland hectares per evidence code (`observed`) |

`residual` = P + I − R − ET − D − ΔS, which is zero by construction. It is kept as a check.

### Rerunning: finished areas are skipped

`run_areas` goes through the areas one by one. An area and period that is already finished is not
made again, so after an interruption, run the same call again and it continues at the first
unfinished area. An area is made again when:

- it has no `_run.json` (written last, so its presence marks a finished run) or an output file is missing
- some of its tiles failed
- it was made with other settings (crop, Kc, irrigation, thresholds, polygons ...), or before the
  dry / moist soil classes existed
- a newer growth-stage folder now applies to the period
- an earlier period in the same call is made again (the soil state carries over)

Finished areas come back under `skipped`, and the mosaic includes them. Maps flagged `provisional`
count as finished. Changes to the boundary file are not detected. Use `skip_existing=False`
(`REPROCESS = True` in the notebook) to make every area again.

## Periods

| `cadence` | Periods | Label |
|---|---|---|
| `14d` (default) | 14-day windows from `period_anchor` (2026-01-01) | `20261022` (first day) |
| `semimonthly` | 1st–15th, 16th–end of month | `202610H1`, `202610H2` |

With no `--periods`, the run makes the last period that has fully ended by today (or `--as-of`).

## Run it

**Colab:** open `notebooks/run_water_availability.ipynb`, the full pipeline notebook (the
ai-cropgrowth layout without the agent). It covers:

1. clone and install, Drive, Earth Engine and Cloud Storage sign-in
2. settings
3. a **quick check** on a small bbox, with maps of cropland share, TAW, f and status, and the daily
   P / ETc / f of a few pixels
4. the plan
5. the periodic run per area (national / regional / provincial / municipal / bbox), with results,
   hectares per class and the mosaic
6. the maps read back from the GeoTIFFs

**Command line:**

```bash
pip install -r requirements.txt
earthengine authenticate            # once
```

```bash
python -m waterbalance plan      --config config.json --periods 20261022
python -m waterbalance harmonize --config config.json --periods 20261022   # stage 1 only
python -m waterbalance run       --config config.json --periods 20261008 20261022
python -m waterbalance run       --config config.json                       # last complete period
python -m waterbalance run       --bbox 120.85 15.55 121.05 15.75 --crop rice --ee-project my-project
```

`config.json` holds `RunConfig` fields (`waterbalance/config.py`); flags override it. See
`config.example.json`.

```python
from waterbalance import RunConfig, Runner
# one map per province of a region + one mosaic per period, saved to Drive
r = Runner(RunConfig(aoi_path="boundary_province.gpkg", aoi_name_col="Pro_Name", region_col="Reg_Name",
                     crop="rice", ee_project="my-project", output_target="gdrive"))
r.run_areas("regional", ["REGION III"], ["20261022"])
r.quick_check((120.90, 15.60, 120.95, 15.65), "20261022")      # daily f series, in memory

r = Runner(RunConfig(aoi_path="boundary_municipal.gpkg", aoi_name_col="Mun_Name",
                     aoi_names=["SCIENCE CITY OF MUÑOZ"], crop="rice", ee_project="my-project"))
r.run(["20261022"])
```

**Main settings:**

| Setting | Default | What it does |
|---|---|---|
| `bbox` / `aoi_path` + `aoi_name_col` + `aoi_names` | — | Area to map |
| `crs`, `resolution_m` | `EPSG:4326`, 100 | Harmonized grid |
| `tile_px` | 128 | Tile side in pixels |
| `max_request_mb`, `max_bands_per_request` | 32, 256 | computePixels request budget |
| `crop` | `generic` | `generic`, `rice`, `maize` (Kc, Zr, p in `config.CROPS`); `kc`, `zr`, `p` override |
| `crop_fraction_min` | 0.5 | Cropland share for a 1 ha cell to count as cropland |
| `irrigation` | `none` | `observed`: service-area cells irrigated only when satellites show them wet or green; `service_area`: every service-area cell irrigated; `auto`: irrigated everywhere (a scenario). Irrigated = refill to FC whenever f < 1 − p |
| `irrigated_path`, `irrigated_layer` | — | NIA irrigation service areas: a vector file, a folder of them (searched recursively) or a list; layer name (default: first) |
| `growth_stage_dir`, `use_stage_kc`, `stage_kc`, `active_stages` | —, true, —, 2 3 4 | ai-cropgrowth run folders; Kc per stage; overrides; stages with a crop growing |
| `evidence_days`, `evidence_unknown` | 30, `irrigated` | `observed`: satellite look-back window; what cloud-hidden cells count as |
| `s1_water_db`, `flood_frac_min`, `green_ndvi_min`, `green_lswi_min`, `s2_cloud_min` | −18, 0.3, 0.5, 0.2, 0.6 | `observed` thresholds |
| `cn_by_hsg` | 67/78/85/89 | Curve numbers for groups A–D (calibrate for bunded paddies) |
| `drainage_tau` | 0.5 | Share of the water above FC drained per day |
| `spinup_days` | 365 | Spin-up when no saved state exists |
| `precip_source` | `gpm` | `gpm` (IMERG V07, ~1 day behind) or `chirps` (CHIRPS daily, weeks behind) |
| `precip_fallback` | `era5` | Use ERA5-Land P on days the source lacks (`none`: fail instead) |
| `tile_workers` | 2 | Tiles processed in parallel |
| `output_target` | `local` | `local` (`output_dir`), `gdrive` (`drive_root`), `gcs` (`gcs_bucket`/`gcs_prefix`), `both` |
| `region_col`, `mosaic_after`, `mosaic_label` | —, true, — | `run_areas`: pick areas by region; one mosaic per period |

Dataset ids and band names are in `config.DATASETS`.

## Tests

```bash
pip install pytest && pytest
```

The tests run offline with a fake Earth Engine fetcher that serves synthetic data in each dataset's
native units. They cover:

- unit conversions
- FAO-56 Example 18 (ET0)
- Saxton & Rawls loam values
- the curve-number runoff formula
- water-balance closure, drying to the wilting point, surplus after heavy rain and auto irrigation
- NIA service areas: folder loading and reprojection, cell-centre masks, irrigation only inside them,
  and the irrigated / rainfed split of the summary
- the satellite check: evidence codes, wet / dry / cloud-hidden cells in a full run, the cache
- growth stages: run-folder choice, mosaic preference, 30 m -> 1 ha mode, stage Kc and the
  by-stage table (also in mosaics)
- skipping finished areas: resuming after an interruption, changed settings or growth stages
- request splitting and retries
- grid alignment and pixel areas
- periods
- the full pipeline: maps, the soil-state carry-over, the cache, and provisional flags

## Limitations / next steps

- Zr and p are season-average constants for each crop. Kc follows ai-cropgrowth's stages when
  `growth_stage_dir` is set; otherwise it is a season average too. The stage maps are monthly, so a
  cell's stage can be up to a month and a half old by the end of a 14-day period.
- Flooded paddies need ponded-water storage, and percolation in place of the drainage term.
- `irrigation='auto'` is a scenario (what full irrigation would add), not observed irrigation.
  `service_area` limits it to the NIA service areas, but still assumes water is delivered whenever
  the crop needs it. `observed` adds a satellite check per period, but once a cell counts as
  irrigated it still gets as much water as it needs. The thresholds (−18 dB, NDVI 0.5, LSWI 0.2)
  are literature defaults: check them against NIA firmed-up areas or field reports. Measured
  volumes and SMAP detection are planned.
- GPM IMERG arrives within about a day, but recent days come from its Late run (Earth Engine
  property `status = 'provisional'`). They are counted in `precip_provisional_days`, and the period
  is flagged `provisional`. The Final run replaces them a few months later. Rerun those periods
  then, and every later one, in order, with `skip_existing=False`. Provisional tiles are always fetched again, never served
  from the cache.
- GPM days are UTC days (08:00–08:00 Philippine time). This doesn't matter for 14-day totals.
- The GPM `status` property and the 48 half-hourly images per day are assumptions from the
  catalog; check them on the first live run. If the property is absent, nothing is flagged as Late
  run, and only incomplete days are flagged.
- The Earth Engine calls have been checked against the API documentation but not yet run live
  from this repository. Run `plan`, then one small bbox first.
