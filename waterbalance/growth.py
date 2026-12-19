"""Rice growth stages from ai-cropgrowth, on the 1 ha grid.

ai-cropgrowth writes one folder per run, named by the date its data runs to:

  <growth_stage_dir>/
  ├── 2026-11-16/
  │   ├── rice_NUEVA_ECIJA_202610.tiff        int16 growth_stage, 30 m, nodata -1
  │   ├── ...                                 (one per province)
  │   ├── mosaic/rice_PHILIPPINES_202610.tiff (all provinces in one file, when made)
  │   └── runs/ ...
  └── 2026-11-30/ ...

For a water-balance period, the newest folder dated on or before the period end is used (the stage
the crop had reached by then, as far as the satellites could tell). Its maps are resampled onto the
1 ha cells by the most common 30 m stage (mode), ignoring nodata.

Stages (ai-cropgrowth):
   0  no rice cycle detected      3  reproductive (panicle initiation -> peak NDVI)
   1  pre-planting / transplanting 4  ripening / maturity
   2  vegetative                  5  harvested / post-harvest
  -1  not cropland / outside      (here also: no stage map covers the cell)

Cells whose stage has no crop in the field (0, 1, 5) are classed as dry / moist SOIL (status 5 / 6)
rather than crop stress: a dry field before planting means planting may be delayed, not that a crop
is suffering. Cells without a stage map (-1) keep the crop classes.

With stage_kc (on by default), the crop coefficient of each rice cell follows its stage during the
period (FAO-56 Table 12, rice): water use is highest from panicle initiation to flowering and falls
while the grain ripens. Harvested fields keep only bare-soil evaporation.
"""
from __future__ import annotations

import datetime as _dt
import glob
import os
import re

import numpy as np

STAGES = {-1: "no stage", 0: "no rice cycle detected", 1: "pre-planting / transplanting",
          2: "vegetative", 3: "reproductive", 4: "ripening / maturity",
          5: "harvested / post-harvest"}

# Kc per stage (FAO-56 Table 12 rice: mid 1.20, end 0.90; bare soil ~0.5). No crop growing (no rice
# detected, pre-planting, harvested): bare-soil evaporation only. Cells without a map keep the preset.
STAGE_KC = {0: 0.50, 1: 0.50, 2: 1.10, 3: 1.20, 4: 0.90, 5: 0.50}

# Stages with a crop in the field: water deficit there is crop stress. Elsewhere it is dry soil
# (status 5 / 6 instead of 1-3).
ACTIVE_STAGES = (2, 3, 4)

_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")


def dated_folders(root):
    """[(date, path)] of the YYYY-MM-DD sub-folders of root, oldest first."""
    if not os.path.isdir(root):
        raise FileNotFoundError(f"growth_stage_dir: {root} not found")
    out = []
    for name in os.listdir(root):
        m = _DATE_RE.match(name)
        p = os.path.join(root, name)
        if m and os.path.isdir(p):
            try:
                out.append((_dt.date(*map(int, m.groups())), p))
            except ValueError:
                continue
    return sorted(out)


def folder_for(root, on_or_before):
    """(date, path) of the newest dated folder on or before the date, or None."""
    d = on_or_before if isinstance(on_or_before, _dt.date) else on_or_before.date()
    cands = [(fd, p) for fd, p in dated_folders(root) if fd <= d]
    return cands[-1] if cands else None


def stage_files(folder):
    """The stage maps of a run folder: the national mosaic when there is one, else every
    province map (rice_*.tif[f], not the QA / summary files)."""
    mosaic = sorted(glob.glob(os.path.join(folder, "mosaic", "*PHILIPPINES*.tif*")))
    if mosaic:
        return mosaic[-1:]
    files = sorted(glob.glob(os.path.join(folder, "*.tif")) + glob.glob(os.path.join(folder, "*.tiff")))
    return [f for f in files if not os.path.basename(f).lower().startswith(("qa_", "summary"))]


class StageMaps:
    """The stage maps of one run folder; resamples them onto any grid tile."""

    def __init__(self, folder):
        import rasterio
        self.folder = folder
        self.files = stage_files(folder)
        if not self.files:
            raise FileNotFoundError(f"no growth-stage maps in {folder}")
        self.bounds, self.periods = [], set()
        for f in self.files:
            with rasterio.open(f) as src:
                self.bounds.append((src.bounds, src.crs))
                if src.tags().get("period"):
                    self.periods.add(src.tags()["period"])

    def stage(self, grid):
        """(h, w) int16 dominant stage per cell, -1 where no map covers it."""
        import rasterio
        from rasterio.warp import Resampling, reproject, transform_bounds
        out = np.full((grid.height, grid.width), -1, np.int16)
        gb = grid.bounds
        for f, (b, crs) in zip(self.files, self.bounds):
            fb = transform_bounds(crs, grid.crs, *b)
            if fb[0] >= gb[2] or fb[2] <= gb[0] or fb[1] >= gb[3] or fb[3] <= gb[1]:
                continue
            tmp = np.full_like(out, -1)
            with rasterio.open(f) as src:
                reproject(rasterio.band(src, 1), tmp, src_nodata=-1, dst_nodata=-1,
                          dst_transform=grid.transform, dst_crs=grid.crs,
                          resampling=Resampling.mode)
            fill = (out == -1) & (tmp != -1)
            out[fill] = tmp[fill]
        return out


def active_mask(stage, active_stages=ACTIVE_STAGES):
    """(h, w) bool: a crop is growing (stage in active_stages) or the stage is unknown (-1)."""
    return np.isin(stage, list(active_stages)) | (stage == -1)


def kc_map(stage, base_kc, stage_kc=None):
    """(h, w) Kc: the stage's coefficient for stages 0-5, base_kc where there is no stage (-1)."""
    table = STAGE_KC if stage_kc is None else {int(k): float(v) for k, v in stage_kc.items()}
    kc = np.full(stage.shape, float(base_kc), np.float64)
    for s, v in table.items():
        kc[stage == s] = v
    return kc
