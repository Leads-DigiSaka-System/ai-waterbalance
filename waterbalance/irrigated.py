"""Irrigated areas: NIA irrigation-system service-area polygons on the 1 ha grid.

The polygons (e.g. the NIA RIS / NIS service areas, one GeoPackage per region) are read once,
reprojected to the grid CRS and burned into each tile as a 0/1 mask: a 1 ha cell is irrigated
when its centre lies inside a service area.

  irrigated_path   a vector file, a folder (every .gpkg / .shp / .geojson under it, recursively)
                   or a list of either
  irrigated_layer  layer to read from each file (default: the file's first layer)

How the mask is used is set by RunConfig.irrigation:
  'none'          rainfed everywhere; the mask is only reported (service_area band / hectares)
  'service_area'  cells inside a service area are irrigated (refilled to field capacity whenever
                  f < 1 - p), cells outside are rainfed
  'observed'      as 'service_area', but in each period only the service-area cells that the
                  satellites show WET or GREEN get water (without irrigated_path: any cropland
                  cell with that evidence). A field that stays wet or green while the rain-fed
                  balance says it is drying out is getting water from somewhere.
  'auto'          every cell irrigated (a scenario)

Satellite evidence per period, over the last evidence_days to the period end (gee.evidence):

  code  meaning                                                       irrigated?
   1    flooded: Sentinel-1 VV < s1_water_db, or Sentinel-2              yes
        LSWI + 0.05 >= EVI, on >= flood_frac_min of the cell at least once
   2    green and moist: max NDVI >= green_ndvi_min and                  yes
        max LSWI >= green_lswi_min
   0    neither (dry, fallow, or a crop drying out)                      no
   3    no clear Sentinel-2 view (cloud) and no flooding seen            evidence_unknown
  -1    not checked (outside the service areas / not cropland)           no
"""
from __future__ import annotations

import glob
import hashlib
import os

import numpy as np

VECTOR_EXT = (".gpkg", ".shp", ".geojson", ".json", ".fgb")


def list_files(path):
    """Vector files named by irrigated_path (file, folder or list), sorted."""
    if not path:
        return []
    items = [path] if isinstance(path, (str, os.PathLike)) else list(path)
    out = []
    for p in items:
        p = os.fspath(p)
        if os.path.isdir(p):
            for ext in VECTOR_EXT:
                out += glob.glob(os.path.join(p, "**", f"*{ext}"), recursive=True)
        elif os.path.exists(p):
            out.append(p)
        else:
            raise FileNotFoundError(f"irrigated_path: {p} not found")
    out = sorted(set(out))
    if not out:
        raise FileNotFoundError(f"irrigated_path: no vector files in {path}")
    return out


def fingerprint(path, layer=None):
    """Short hash of the files (names and sizes): changes when the polygons are replaced."""
    if not path:
        return None
    parts = [f"{os.path.basename(f)}:{os.path.getsize(f)}" for f in list_files(path)]
    return hashlib.md5(("|".join(parts) + f"|{layer}").encode()).hexdigest()[:10]


class ServiceAreas:
    """The service-area polygons in the grid CRS, with a spatial index for per-tile masks."""

    def __init__(self, path, crs, layer=None):
        import geopandas as gpd
        import pandas as pd
        frames = []
        for f in list_files(path):
            g = gpd.read_file(f, layer=layer) if layer else gpd.read_file(f)
            if g.crs is None:
                raise ValueError(f"{f} has no CRS")
            g = g[g.geometry.notna() & ~g.geometry.is_empty]
            g = g[g.geom_type.isin(["Polygon", "MultiPolygon"])]
            if len(g):
                frames.append(g[["geometry"]].to_crs(crs).assign(source=os.path.basename(f)))
        if not frames:
            raise ValueError(f"irrigated_path: no polygons in {path}")
        gdf = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=crs)
        gdf["geometry"] = gdf.geometry.make_valid() if hasattr(gdf.geometry, "make_valid") \
            else gdf.geometry.buffer(0)
        self.gdf = gdf
        self.files = sorted(gdf["source"].unique())
        self._sindex = gdf.sindex

    def __len__(self):
        return len(self.gdf)

    def mask(self, grid):
        """(height, width) bool: True where the cell centre is inside a service area."""
        from rasterio.features import geometry_mask
        from shapely.geometry import box
        idx = self._sindex.query(box(*grid.bounds))
        if len(idx) == 0:
            return np.zeros((grid.height, grid.width), bool)
        geoms = [g for g in self.gdf.geometry.iloc[idx] if g is not None and not g.is_empty]
        return ~geometry_mask(geoms, out_shape=(grid.height, grid.width),
                              transform=grid.transform, all_touched=False)


EVIDENCE = {-1: "not checked", 0: "dry / no evidence", 1: "flooded", 2: "green and moist",
            3: "no observation"}


def classify_evidence(ev, cfg, candidates=None):
    """Evidence layers (gee.evidence) -> (code (h, w) int8, irrigated (h, w) bool).
    candidates: cells to check (default all)."""
    def g(k):
        return np.asarray(ev[k], dtype=np.float64)
    s2_n = np.nan_to_num(g("s2_n"))
    flood = (np.nan_to_num(g("s1_flood")) >= cfg.flood_frac_min) | \
            (np.nan_to_num(g("s2_flood")) >= cfg.flood_frac_min)
    green = (np.nan_to_num(g("ndvi_max"), nan=-1) >= cfg.green_ndvi_min) & \
            (np.nan_to_num(g("lswi_max"), nan=-1) >= cfg.green_lswi_min)
    code = np.zeros(s2_n.shape, np.int8)
    code[green] = 2
    code[(s2_n == 0) & ~flood] = 3          # greenness unknown without a clear optical view;
                                            # Sentinel-1 can only prove standing water
    code[flood] = 1
    if candidates is not None:
        code[~np.asarray(candidates, bool)] = -1
    irrigated = (code == 1) | (code == 2)
    if cfg.evidence_unknown == "irrigated":
        irrigated |= code == 3
    return code, irrigated
