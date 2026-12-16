"""Irrigated areas: NIA irrigation-system service-area polygons on the 1 ha grid.

The polygons (e.g. the NIA RIS / NIS service areas, one GeoPackage per region) are read once,
reprojected to the grid CRS and burned into each tile as a 0/1 mask: a 1 ha cell is irrigated
when its centre lies inside a service area.

  irrigated_path   a vector file, a folder (every .gpkg / .shp / .geojson under it, recursively)
                   or a list of either
  irrigated_layer  layer to read from each file (default: the file's first layer)

How the mask is used is set by RunConfig.irrigation:
  'none'          rainfed everywhere; the mask only splits the outputs (irrigated vs rainfed)
  'service_area'  cells inside a service area are irrigated (refilled to field capacity whenever
                  f < 1 - p), cells outside are rainfed
  'auto'          every cell irrigated (a scenario)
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
