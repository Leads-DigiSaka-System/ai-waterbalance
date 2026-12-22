"""End-to-end runs: AOI -> tiles -> stage 1 (harmonize) -> stage 2 (water balance, f) -> maps.

  Runner.plan(periods)         tiles, requests and dates, nothing downloaded
  Runner.harmonize(periods)    stage 1 only: harmonized 1 ha tiles cached under work_dir
  Runner.run(periods)          stage 1 (from cache when present) + stage 2, writes the outputs

Soil state carries over between runs: the root-zone storage S at each period's end is saved per
tile, so the next 14-day run starts from it and needs only that period's data. Without a saved
state (first run, or settings changed), the tile is spun up over `spinup_days` before the period,
starting from field capacity.

  Runner.run_areas(level, names, periods)   one map per area (province, municipality ...) and
                                            a mosaic of them per period; areas already
                                            finished are skipped, so a rerun resumes
  Runner.quick_check(bbox, period)          small area, in memory, with the DAILY f series

Outputs per period, under <output root>/<AOI>/<period>/ (output_dir, or drive_root for 'gdrive' /
'both'; copied to gs://gcs_bucket/gcs_prefix/... for 'gcs' / 'both'):
  wa_<AOI>_<period>_status.tif    int16  status class (-1 no data, 1 severe, 2 moderate,
                                         3 adequate, 4 surplus, 5 dry soil / 6 moist soil
                                         where no crop is growing)
  wa_<AOI>_<period>_balance.tif   float32 bands: f_end, f_min, stress_days, P, I, R, ET, D, dS,
                                         S_end, TAW, crop_frac, residual (mm unless noted),
                                         service_area (1 inside an NIA service area), irrigated
                                         (1 = got irrigation water in the period), irr_evidence
                                         (satellite evidence code, irrigated.EVIDENCE),
                                         growth_stage (ai-cropgrowth stage, -1 none), Kc
  wa_<AOI>_<period>_summary.csv   hectares per status class; cropland in service areas, irrigated
                                  and rainfed
  wa_<AOI>_<period>_by_stage.csv  cropland hectares per growth stage x status class
  wa_<AOI>_<period>_stats.csv     crop-area-weighted means of every balance term
  wa_<AOI>_<period>_run.json      settings, tiles, failures, provisional-precipitation days
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import io
import json
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from . import balance as bal
from . import gee
from . import harmonize as hz
from . import periods as per
from . import store
from .config import DATASETS, RunConfig
from .grid import Grid, geometry_mask, lonlat_to_crs, res_in_crs
from . import growth as gr
from . import irrigated as irr
from .irrigated import ServiceAreas

BALANCE_BANDS = ["f_end", "f_min", "stress_days", "P", "I", "R", "ET", "D", "dS", "S_end",
                 "TAW", "crop_frac", "residual", "service_area", "irrigated", "irr_evidence", "growth_stage", "Kc"]
OUTPUT_SUFFIXES = ("_status.tif", "_balance.tif", "_summary.csv", "_by_stage.csv", "_stats.csv",
                   "_run.json")   # _run.json last: it marks the area as finished
EVIDENCE_SETTLE_DAYS = 5          # newer satellite scenes may still arrive: don't cache before


def _is_provisional(ds):
    """Harmonized tile with precipitation that will still change (ERA5 fallback days, or GPM
    Late-run / incomplete days)."""
    return any(v in ds and bool(ds[v].values.any()) for v in ("p_fallback", "p_provisional"))


def _safe_label(label):
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(label).upper())


def _h(obj, n=10):
    return hashlib.md5(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:n]


AREA_LEVELS = ("bbox", "national", "regional", "provincial", "municipal")


class Runner:
    def __init__(self, cfg: RunConfig, fetcher=None, log=print, gcs_client=None, aoi=None,
                 service_areas=None):
        """aoi: optional (geometry EPSG:4326, label) overriding cfg.bbox / cfg.aoi_path.
        service_areas: optional ServiceAreas already loaded (shared between area runs)."""
        self.cfg = cfg
        self._service_areas = service_areas
        self._stage_maps = {}
        self.log = log
        self._fetcher = fetcher
        self.gcs_client = gcs_client
        self._aoi = None
        self._gdf = None
        if aoi is not None:
            geom, label = aoi
            self._aoi = (geom, _safe_label(label))
        if cfg.output_target in ("gcs", "both") and not cfg.gcs_bucket:
            raise ValueError("output_target 'gcs' / 'both' needs gcs_bucket")

    # ---------------------------------------------------------- inputs
    @property
    def fetcher(self):
        if self._fetcher is None:
            self._fetcher = gee.EEFetcher(self.cfg, log=self.log)
        return self._fetcher

    def service_areas(self):
        """Irrigation service-area polygons (irrigated_path) in the grid CRS, or None."""
        if self._service_areas is None and self.cfg.irrigated_path:
            self._service_areas = ServiceAreas(self.cfg.irrigated_path, self.cfg.crs,
                                               self.cfg.irrigated_layer)
            self.log(f"irrigation service areas: {len(self._service_areas)} polygon(s) from "
                     f"{len(self._service_areas.files)} file(s)")
        return self._service_areas

    def service_area_mask(self, tgrid):
        """(h, w) bool: cells inside an irrigation service area (all False without irrigated_path)."""
        sa = self.service_areas()
        return sa.mask(tgrid) if sa is not None else np.zeros((tgrid.height, tgrid.width), bool)

    def stage_maps(self, period):
        """Growth-stage maps for a period (newest run folder on or before the period's last day),
        or None (no growth_stage_dir, or no folder that early)."""
        if not self.cfg.growth_stage_dir:
            return None
        last = (period.end - pd.Timedelta(days=1)).date()
        hit = gr.folder_for(self.cfg.growth_stage_dir, last)
        if hit is None:
            self.log(f"  no growth-stage folder on or before {last}: stages not used")
            return None
        if hit[1] not in self._stage_maps:
            self._stage_maps[hit[1]] = gr.StageMaps(hit[1])
        return self._stage_maps[hit[1]]

    def stage_and_kc(self, tgrid, period, n_days, i0):
        """-> (growth stage (h, w) int16, Kc for run_bucket: a number, or (n_days, h, w) whose
        spin-up days use the crop preset and the period's days the stage's Kc)."""
        crop = self.cfg.crop_params()
        maps = self.stage_maps(period)
        stage = maps.stage(tgrid) if maps is not None else \
            np.full((tgrid.height, tgrid.width), -1, np.int16)
        if maps is None or not self.cfg.use_stage_kc:
            return stage, crop["kc"]
        kc = np.empty((n_days, tgrid.height, tgrid.width), np.float32)
        kc[:i0] = crop["kc"]
        kc[i0:] = gr.kc_map(stage, crop["kc"], self.cfg.stage_kc_table())
        return stage, kc

    def _evidence_path(self, tgrid, start, end_excl):
        k = _h({"s2": DATASETS["s2"], "s1": DATASETS["s1"], "cloud": self.cfg.s2_cloud_min,
                "water": self.cfg.s1_water_db})
        return os.path.join(self.cfg.work_dir, "evidence", k,
                            f"{self._tile_key(tgrid)}_{start:%Y%m%d}_{end_excl:%Y%m%d}.npz")

    def evidence_tile(self, tgrid, start, end_excl):
        """Satellite irrigation evidence of a tile over [start, end_excl) (dict of (h, w)), cached
        once the window is EVIDENCE_SETTLE_DAYS old."""
        start, end_excl = pd.Timestamp(start), pd.Timestamp(end_excl)
        path = self._evidence_path(tgrid, start, end_excl)
        if os.path.exists(path):
            with np.load(path) as z:
                return {k: z[k] for k in z.files}
        ev = self.fetcher.evidence(tgrid, start, end_excl)
        if end_excl + pd.Timedelta(days=EVIDENCE_SETTLE_DAYS) <= pd.Timestamp.today().normalize():
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.savez_compressed(path + ".part.npz", **ev)
            os.replace(path + ".part.npz", path)
        return ev

    def irrigation_masks(self, tgrid, crop_mask, period, n_days, i0):
        """Which cells get irrigation water.
        -> (mask for run_bucket: (h, w), or (n_days, h, w) for 'observed', where the days before
            i0 (spin-up) use the service areas and the period's days use the evidence;
            service_area (h, w); irrigated in the period (h, w); evidence code (h, w))"""
        c = self.cfg
        shape = (tgrid.height, tgrid.width)
        sa = self.service_area_mask(tgrid)
        code = np.full(shape, -1, np.int8)
        if c.irrigation == "none":
            irrigated = np.zeros(shape, bool)
        elif c.irrigation == "auto":
            irrigated = np.ones(shape, bool)
        elif c.irrigation == "service_area":
            irrigated = sa
        else:                                                # observed
            cand = (sa if c.irrigated_path else np.ones(shape, bool)) & crop_mask
            irrigated = np.zeros(shape, bool)
            if cand.any():
                ev = self.evidence_tile(tgrid, period.end - pd.Timedelta(days=c.evidence_days),
                                        period.end)
                code, irrigated = irr.classify_evidence(ev, c, cand)
                irrigated &= cand
            daily = np.empty((n_days,) + shape, bool)
            daily[:i0] = sa if c.irrigated_path else False
            daily[i0:] = irrigated
            return daily, sa, irrigated, code
        return irrigated, sa, irrigated, code

    def aoi(self):
        """(geometry in EPSG:4326, label)."""
        if self._aoi is not None:
            return self._aoi
        cfg = self.cfg
        from shapely.geometry import box
        if cfg.bbox:
            geom, label = box(*cfg.bbox), cfg.aoi_label or "AOI"
        elif cfg.aoi_path:
            import geopandas as gpd
            gdf = gpd.read_file(cfg.aoi_path).to_crs("EPSG:4326")
            if cfg.aoi_names:
                if not cfg.aoi_name_col:
                    raise ValueError("aoi_names needs aoi_name_col")
                want = {str(n).strip().upper() for n in cfg.aoi_names}
                col = gdf[cfg.aoi_name_col].astype(str).str.strip().str.upper()
                gdf = gdf[col.isin(want)]
                found = set(col[col.isin(want)])
                if want - found:
                    raise ValueError(f"not found in {cfg.aoi_name_col}: {sorted(want - found)}")
            if gdf.empty:
                raise ValueError("the AOI selection is empty")
            geom = gdf.geometry.union_all() if hasattr(gdf.geometry, "union_all") \
                else gdf.geometry.unary_union
            label = cfg.aoi_label or ("_".join(cfg.aoi_names) if cfg.aoi_names else "AOI")
        else:
            raise ValueError("set bbox or aoi_path")
        self._aoi = (geom, _safe_label(label))
        return self._aoi

    def grid(self):
        geom, _ = self.aoi()
        g = lonlat_to_crs(geom, self.cfg.crs)
        return Grid.for_bounds(g.bounds, res_in_crs(self.cfg.resolution_m, self.cfg.crs),
                               self.cfg.crs), g

    def tiles(self):
        grid, g = self.grid()
        return grid, g, grid.tiles(self.cfg.tile_px, g)

    def resolve_periods(self, periods=None, as_of=None):
        """periods: None (last complete period as of as_of / today), a label, a list of labels,
        or Period tuples."""
        c = self.cfg
        if periods is None:
            as_of = as_of or _dt.date.today().isoformat()
            return [per.last_complete_period(as_of, c.cadence, c.period_anchor)]
        if isinstance(periods, (str, per.Period)):
            periods = [periods]
        out = [p if isinstance(p, per.Period) else per.parse_label(p, c.cadence, c.period_anchor)
               for p in periods]
        return sorted(out, key=lambda p: p.start)

    # ---------------------------------------------------------- cache paths
    def _tile_key(self, tgrid):
        return _h(tgrid.key(), 12)

    def _static_path(self, tgrid):
        c = self.cfg
        k = _h({"wc": DATASETS["worldcover"], "soil": DATASETS["soil"], "crop": c.crop_params(),
                "cn": c.cn_by_hsg, "cmin": c.crop_fraction_min})
        return os.path.join(c.work_dir, "static", k, f"{self._tile_key(tgrid)}.npz")

    def _harmonized_path(self, tgrid, start, end_excl):
        c = self.cfg
        k = _h({"v": hz.HARMONIZE_VERSION, "precip": c.precip_source,
                "p_ds": DATASETS[c.precip_source],
                "era5": DATASETS["era5"], "pf": c.precip_fallback})
        return os.path.join(c.work_dir, "harmonized", k,
                            f"{self._tile_key(tgrid)}_{start:%Y%m%d}_{end_excl:%Y%m%d}.npz")

    def _state_path(self, tgrid, date):
        return os.path.join(self.cfg.work_dir, "state", self.cfg.model_hash(),
                            self._tile_key(tgrid), f"S_{pd.Timestamp(date):%Y%m%d}.npy")

    # ---------------------------------------------------------- stage 1
    def static_tile(self, tgrid):
        """Harmonized static layers (dict) of a tile, cached; None when the tile has no cropland."""
        path = self._static_path(tgrid)
        if os.path.exists(path):
            ds = store.load_dataset(path)
            return None if ds is None else {v: ds[v].values for v in ds.data_vars}
        st = hz.harmonize_static(self.fetcher.static(tgrid), self.cfg)
        if not st["crop_mask"].any():
            store.save_skip(path, "no_cropland")
            return None
        import xarray as xr
        store.save_dataset(path, xr.Dataset({k: (("y", "x"), v) for k, v in st.items()},
                                            coords={"y": tgrid.ys, "x": tgrid.xs}))
        return st

    def harmonized_tile(self, tgrid, start, end_excl):
        """Harmonized Dataset of a tile over [start, end_excl) (cached), or None (no cropland)."""
        start, end_excl = pd.Timestamp(start), pd.Timestamp(end_excl)
        st = self.static_tile(tgrid)
        if st is None:
            return None
        path = self._harmonized_path(tgrid, start, end_excl)
        if os.path.exists(path):
            ds = store.load_dataset(path)
            if ds is None or not _is_provisional(ds):
                return ds
            # provisional (ERA5 precipitation, or GPM Late run, on some days): fetch again,
            # the final precipitation may be out now
        ds = hz.harmonize_tile(self.fetcher, tgrid, start, end_excl, self.cfg, static=st,
                               log=self.log)
        if ds is not None:
            store.save_dataset(path, ds)
        return ds

    def _window(self, tgrid, period):
        """(start, S0 or None): from the saved state at the period start, else spin-up."""
        s0 = store.load_state(self._state_path(tgrid, period.start))
        if s0 is not None:
            return period.start, s0
        return period.start - pd.Timedelta(days=self.cfg.spinup_days), None

    # ---------------------------------------------------------- planning
    def plan(self, periods=None, as_of=None):
        grid, _, tiles = self.tiles()
        ps = self.resolve_periods(periods, as_of)
        n_era5 = len(DATASETS["era5"]["bands"])
        rows = []
        for p in ps:
            starts = [self._window(tg, p)[0] for _, tg in tiles]
            n_spin = sum(s < p.start for s in starts)
            days = [(p.end - s).days for s in starts]
            req = sum(gee.request_count(n_era5, d, tg, self.cfg) + gee.request_count(1, d, tg, self.cfg)
                      for d, (_, tg) in zip(days, tiles))
            rows.append({"period": p.label, "start": str(p.start.date()),
                         "end": str((p.end - pd.Timedelta(days=1)).date()),
                         "tiles": len(tiles), "tiles_spinup": int(n_spin),
                         "max_daily_requests": int(req)})
        _, label = self.aoi()
        return {"aoi": label, "grid": {"crs": grid.crs, "res": grid.res, "width": grid.width,
                                       "height": grid.height}, "periods": rows}

    def harmonize(self, periods=None, as_of=None):
        """Stage 1 only: build (and cache) every harmonized tile the periods need."""
        grid, _, tiles = self.tiles()
        done = []
        for p in self.resolve_periods(periods, as_of):
            res = self._for_tiles(tiles, lambda tg: self.harmonized_tile(tg, self._window(tg, p)[0],
                                                                           p.end))
            done.append({"period": p.label, "tiles": len(tiles),
                         "with_cropland": sum(r is not None for r, _ in res.values()),
                         "failed": {t: e for t, (_, e) in res.items() if e}})
        return done

    # ---------------------------------------------------------- stage 2
    def _tile_period(self, tgrid, period, geom_crs):
        start, s0 = self._window(tgrid, period)
        ds = self.harmonized_tile(tgrid, start, period.end)
        if ds is None:
            return None
        crop = self.cfg.crop_params()
        fc, wp, sat = ds["FC"].values, ds["WP"].values, ds["SAT"].values
        if s0 is None:
            s0 = fc
        i0 = (period.start - start).days
        i1 = i0 + (period.end - period.start).days
        mask, sa, irrigated, code = self.irrigation_masks(
            tgrid, ds["crop_mask"].values == 1, period, ds["P"].shape[0], i0)
        stage, kc = self.stage_and_kc(tgrid, period, ds["P"].shape[0], i0)
        s_end, res = bal.run_bucket(ds["P"].values, ds["ET0"].values, fc, wp, sat,
                                    ds["CN"].values, s0, kc, crop["p"],
                                    self.cfg.drainage_tau, self.cfg.irrigation,
                                    periods=[(period.label, i0, i1)], irrigated=mask)
        store.save_state(self._state_path(tgrid, period.end), s_end)
        r = res[period.label]
        valid = (ds["crop_mask"].values == 1) & geometry_mask(tgrid, geom_crs)
        r["TAW"] = ds["TAW"].values
        r["crop_frac"] = ds["crop_frac"].values
        r["service_area"] = sa.astype(np.float32)
        r["irrigated"] = irrigated.astype(np.float32)
        r["irr_evidence"] = code.astype(np.float32)
        r["growth_stage"] = stage.astype(np.float32)
        r["Kc"] = np.broadcast_to(np.asarray(kc[-1] if np.ndim(kc) == 3 else kc, np.float32),
                                  stage.shape).astype(np.float32)
        active = gr.active_mask(stage, self.cfg.active_stages or gr.ACTIVE_STAGES)
        status = bal.classify(r["f_end"], crop["p"], self.cfg.severe_f, valid, active)
        bands = {b: np.where(valid, r[b], np.nan).astype(np.float32) for b in BALANCE_BANDS}
        fb = ds["p_fallback"].values[i0:i1]
        pv = ds["p_provisional"].values[i0:i1] if "p_provisional" in ds else np.zeros(0)
        return {"status": status, "bands": bands, "valid": valid, "irrigated": irrigated & valid,
                "service_area": sa & valid, "evidence": np.where(valid, code, -1),
                "stage": np.where(valid, stage, -1),
                "p_fallback_days": int(fb.sum()), "p_provisional_days": int(pv.sum()),
                "spinup": start < period.start}

    def _for_tiles(self, tiles, fn):
        """Run fn(tile_grid) over tiles in parallel -> {tile_id: (result, error)}."""
        out = {}

        def wrap(tg):
            last = None
            for attempt in range(3):
                try:
                    return fn(tg), None
                except hz.DataNotReady as e:
                    return None, f"DataNotReady: {e}"
                except hz.BadData as e:                    # retrying would give the same
                    return None, f"BadData: {e}"
                except Exception as e:                     # noqa: BLE001
                    last = e
                    self.log(f"  tile error ({e.__class__.__name__}: {e}) — retry {attempt + 1}/2")
                    time.sleep(2 * (attempt + 1))
            traceback.print_exception(last)
            return None, repr(last)

        workers = max(1, int(self.cfg.tile_workers))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(wrap, tg): tid for tid, tg in tiles}
            for k, f in enumerate(as_completed(futs), 1):
                out[futs[f]] = f.result()
                if k % 10 == 0 or k == len(futs):
                    self.log(f"  {k}/{len(futs)} tiles")
        return out

    def run(self, periods=None, as_of=None):
        """Both stages for each period, in date order (so soil state chains). -> [summary dict]."""
        grid, geom_crs, tiles = self.tiles()
        _, label = self.aoi()
        crop = self.cfg.crop_params()
        self.service_areas()                                 # load once, before the tile threads
        self.log(f"{label}: grid {grid.width} x {grid.height} px ({grid.crs}, "
                 f"{self.cfg.resolution_m:g} m), {len(tiles)} tile(s)")
        summaries = []
        for p in self.resolve_periods(periods, as_of):
            self.log(f"period {p.label} ({p.start.date()} .. {(p.end - pd.Timedelta(days=1)).date()})")
            out_root = self.cfg.output_root()
            out_dir = os.path.join(out_root, label, p.label)
            stem = os.path.join(out_dir, f"wa_{label}_{p.label}")
            tags = {"period_start": p.start.date(), "period_end_exclusive": p.end.date(),
                    "crop": self.cfg.crop, "kc": crop["kc"], "zr_m": crop["zr"], "p": crop["p"],
                    "irrigation": self.cfg.irrigation,
                    "irrigated_files": json.dumps(self.service_areas().files
                                                  if self.service_areas() else []),
                    "f": "(S - WP) / (FC - WP)",
                    "status": json.dumps(bal.STATUS)}
            w_status = store.RasterWriter(stem + "_status.tif", grid, ["status"], "int16", -1, tags)
            w_bal = store.RasterWriter(stem + "_balance.tif", grid, BALANCE_BANDS, "float32",
                                       np.nan, tags)
            area_ha = {s: 0.0 for s in bal.STATUS if s != -1}
            pix = {s: 0 for s in bal.STATUS if s != -1}
            crop_ha = {s: 0.0 for s in bal.STATUS if s != -1}
            irr_ha = {s: 0.0 for s in bal.STATUS if s != -1}
            sa_ha = {s: 0.0 for s in bal.STATUS if s != -1}
            ev_ha = {e: 0.0 for e in irr.EVIDENCE if e != -1}
            st_ha = {(g, s): 0.0 for g in gr.STAGES for s in bal.STATUS if s != -1}
            maps = self.stage_maps(p)                        # load once, before the tile threads
            sums, wsum, fb_days, pv_days, n_spin = {b: 0.0 for b in BALANCE_BANDS}, 0.0, 0, 0, 0
            tile_grids = dict(tiles)

            results = self._for_tiles(tiles, lambda tg: self._tile_period(tg, p, geom_crs))
            failed = {t: e for t, (_, e) in results.items() if e}
            for tid, (r, _) in results.items():
                if r is None:
                    continue
                tg = tile_grids[tid]
                w_status.write(tg, {"status": r["status"]})
                w_bal.write(tg, r["bands"])
                ha = tg.pixel_area_ha()
                cf = r["bands"]["crop_frac"]
                for s in pix:
                    m = r["status"] == s
                    pix[s] += int(m.sum())
                    area_ha[s] += float(ha[m].sum())
                    crop_ha[s] += float((ha * np.nan_to_num(cf))[m].sum())
                    irr_ha[s] += float((ha * np.nan_to_num(cf))[m & r["irrigated"]].sum())
                    sa_ha[s] += float((ha * np.nan_to_num(cf))[m & r["service_area"]].sum())
                for e in ev_ha:
                    ev_ha[e] += float((ha * np.nan_to_num(cf))[r["evidence"] == e].sum())
                for g, s in st_ha:
                    st_ha[(g, s)] += float((ha * np.nan_to_num(cf))[
                        (r["stage"] == g) & (r["status"] == s)].sum())
                wts = np.where(r["valid"], ha * np.nan_to_num(cf), 0.0)
                for b in BALANCE_BANDS:
                    sums[b] += float(np.nansum(np.nan_to_num(r["bands"][b]) * wts))
                wsum += float(wts.sum())
                fb_days = max(fb_days, r["p_fallback_days"])
                pv_days = max(pv_days, r["p_provisional_days"])
                n_spin += int(r["spinup"])
            # the old _run.json marks a finished area: gone before its files are replaced, and
            # written again last, so an interrupted run is never taken for a finished one
            if os.path.exists(stem + "_run.json"):
                os.remove(stem + "_run.json")
            w_status.close()
            w_bal.close()

            summary = pd.DataFrame([{"status": s, "class": bal.STATUS[s], "pixels": pix[s],
                                     "hectares": round(area_ha[s], 2),
                                     "cropland_hectares": round(crop_ha[s], 2),
                                     "service_area_cropland_hectares": round(sa_ha[s], 2),
                                     "irrigated_cropland_hectares": round(irr_ha[s], 2),
                                     "rainfed_cropland_hectares": round(crop_ha[s] - irr_ha[s], 2)}
                                    for s in pix])
            tot = summary["hectares"].sum()
            summary["share_pct"] = (100 * summary["hectares"] / tot).round(2) if tot else 0.0
            summary.to_csv(stem + "_summary.csv", index=False)
            by_stage = pd.DataFrame([{"growth_stage": g, "stage": gr.STAGES[g], "status": s,
                                      "class": bal.STATUS[s], "cropland_hectares": round(v, 2)}
                                     for (g, s), v in st_ha.items()])
            by_stage.to_csv(stem + "_by_stage.csv", index=False)
            stats = pd.DataFrame([{"variable": b, "crop_area_weighted_mean":
                                   (sums[b] / wsum if wsum else np.nan)} for b in BALANCE_BANDS])
            stats.to_csv(stem + "_stats.csv", index=False)

            info = {"aoi": label, "period": p.label, "start": str(p.start.date()),
                    "end": str((p.end - pd.Timedelta(days=1)).date()),
                    "tiles": len(tiles),
                    "tiles_with_cropland": sum(r is not None for r, _ in results.values()),
                    "tiles_spun_up": n_spin, "failed_tiles": failed,
                    "precip_source": self.cfg.precip_source,
                    "irrigation": self.cfg.irrigation,
                    "irrigated_files": self.service_areas().files if self.service_areas() else [],
                    "growth_stage_folder": maps.folder if maps is not None else None,
                    "growth_stage_periods": sorted(maps.periods) if maps is not None else [],
                    "evidence_cropland_hectares": ({irr.EVIDENCE[e]: round(v, 2)
                                                    for e, v in ev_ha.items()}
                                                   if self.cfg.irrigation == "observed" else None),
                    "precip_from_era5_days": fb_days,
                    "precip_provisional_days": pv_days,
                    "provisional": bool(fb_days or pv_days or failed),
                    "outputs": {"status": stem + "_status.tif", "balance": stem + "_balance.tif",
                                "summary": stem + "_summary.csv", "stats": stem + "_stats.csv",
                                "by_stage": stem + "_by_stage.csv"},
                    "output_hash": self.cfg.output_hash(),
                    "config": {k: v for k, v in vars(self.cfg).items()}}
            with open(stem + "_run.json.part", "w", encoding="utf-8") as fh:
                json.dump(info, fh, indent=2, default=str)
            os.replace(stem + "_run.json.part", stem + "_run.json")
            if failed:
                self.log(f"  {len(failed)} tile(s) failed — rerun to retry (finished tiles are cached)")
            if self.cfg.output_target in ("gcs", "both"):
                files = [stem + sfx for sfx in OUTPUT_SUFFIXES]
                info["uris"] = store.upload_files(self.gcs_client or _gcs_client(),
                                                  self.cfg.gcs_bucket, self.cfg.gcs_prefix,
                                                  out_root, files, log=self.log)
                self.log(f"  uploaded to {info['uris'][0].rsplit('/', 1)[0]}/")
                if self.cfg.output_target == "gcs":
                    for f_ in files:
                        os.remove(f_)
            self.log(f"  wrote {stem}_status.tif")
            info["summary"] = summary.to_dict("records")
            summaries.append(info)
        return summaries


    # ---------------------------------------------------------- many areas
    def boundaries(self):
        """The boundary file (aoi_path) as a GeoDataFrame in EPSG:4326 (read once)."""
        if self._gdf is None:
            import geopandas as gpd
            if not self.cfg.aoi_path:
                raise ValueError("set aoi_path (boundary file)")
            self._gdf = gpd.read_file(self.cfg.aoi_path).to_crs("EPSG:4326")
        return self._gdf

    def list_areas(self, column=None):
        """Sorted names in `column` (default aoi_name_col) of the boundary file."""
        col = column or self.cfg.aoi_name_col
        return sorted(self.boundaries()[col].astype(str).str.strip().unique())

    def select_areas(self, level, names=None):
        """[(name, geometry)] for a run:
           'national'   every feature of aoi_path (one map per aoi_name_col value)
           'regional'   features whose region_col is in names
           'provincial' / 'municipal'   features whose aoi_name_col is in names
        Names match ignoring case and surrounding spaces."""
        if level not in AREA_LEVELS[1:]:
            raise ValueError(f"level must be one of {AREA_LEVELS[1:]}")
        gdf = self.boundaries()
        col = self.cfg.aoi_name_col
        if not col:
            raise ValueError("set aoi_name_col")
        key = gdf[col].astype(str).str.strip()
        if level == "regional":
            if not self.cfg.region_col:
                raise ValueError("regional runs need region_col")
            want = {str(n).strip().upper() for n in names or []}
            reg = gdf[self.cfg.region_col].astype(str).str.strip().str.upper()
            missing = want - set(reg)
            if missing:
                raise ValueError(f"not found in {self.cfg.region_col}: {sorted(missing)}")
            gdf, key = gdf[reg.isin(want)], key[reg.isin(want)]
        elif level in ("provincial", "municipal"):
            want = {str(n).strip().upper() for n in names or []}
            if not want:
                raise ValueError(f"{level} runs need names")
            up = key.str.upper()
            missing = want - set(up)
            if missing:
                raise ValueError(f"not found in {col}: {sorted(missing)}")
            gdf, key = gdf[up.isin(want)], key[up.isin(want)]
        out = []
        for name in sorted(key.unique()):
            g = gdf[key == name].geometry
            out.append((name, g.union_all() if hasattr(g, "union_all") else g.unary_union))
        return out

    def area_runner(self, name, geom):
        """Runner for one area of the boundary file (shares the fetcher and GCS client)."""
        cfg = dataclasses.replace(self.cfg, bbox=None, aoi_label=name)
        return Runner(cfg, fetcher=self._fetcher, log=self.log, gcs_client=self.gcs_client,
                      aoi=(geom, name), service_areas=self.service_areas())

    # ---------------------------------------------------------- finished areas
    def _stem(self, period):
        label = self.aoi()[1]
        return os.path.join(self.cfg.output_root(), label, period.label,
                            f"wa_{label}_{period.label}")

    def _blob(self, path):
        """The Cloud Storage object an output file is uploaded to."""
        rel = os.path.relpath(path, self.cfg.output_root()).replace(os.sep, "/")
        prefix = (self.cfg.gcs_prefix or "").strip("/")
        if self.gcs_client is None:
            self.gcs_client = _gcs_client()
        return self.gcs_client.bucket(self.cfg.gcs_bucket).blob(f"{prefix}/{rel}" if prefix else rel)

    def _read_output(self, path):
        """Text of an output file (from Cloud Storage for 'gcs'), or None when it isn't there."""
        if self.cfg.output_target == "gcs":
            blob = self._blob(path)
            return blob.download_as_bytes().decode("utf-8") if blob.exists() else None
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as fh:
            return fh.read()

    def finished(self, period):
        """Is this area's map of the period already made, with the current settings?
        -> (the run's summary dict as returned by run(), None), or (None, why it has to be made).
        Maps flagged provisional count as finished: nearly every fresh period is."""
        stem = self._stem(period)
        text = self._read_output(stem + "_run.json")
        if text is None:
            return None, "not processed yet"
        try:
            info = json.loads(text)
        except ValueError:
            return None, "incomplete run"
        if info.get("failed_tiles"):
            return None, f"{len(info['failed_tiles'])} tile(s) failed"
        if self.cfg.output_target != "gcs" and \
                not all(os.path.exists(stem + sfx) for sfx in OUTPUT_SUFFIXES):
            return None, "output files missing"
        if self.cfg.output_target in ("gcs", "both") and \
                not all(self._blob(stem + sfx).exists() for sfx in OUTPUT_SUFFIXES):
            return None, "not fully uploaded"
        if _recorded_hash(info) != self.cfg.output_hash():
            return None, "made with other settings or an older version"
        used = info.get("growth_stage_folder")
        maps = self.stage_maps(period)
        now = os.path.basename(maps.folder) if maps is not None else None
        if (os.path.basename(used) if used else None) != now:
            return None, f"growth stages changed ({os.path.basename(used) if used else None} -> {now})"
        info.pop("config", None)
        info["outputs"] = {k: stem + os.path.basename(v)[len(os.path.basename(stem)):]
                           for k, v in info["outputs"].items()}
        if self.cfg.output_target in ("gcs", "both"):
            info["uris"] = [f"gs://{self.cfg.gcs_bucket}/{self._blob(stem + sfx).name}"
                            for sfx in OUTPUT_SUFFIXES]
        info["summary"] = pd.read_csv(io.StringIO(
            self._read_output(stem + "_summary.csv"))).to_dict("records")
        return info, None

    def split_finished(self, periods):
        """-> ([summary dict of each finished period], [(period, reason) still to make]).
        Each period starts from the soil state of the one before, so once a period has to be
        made, every later one is made again too."""
        done, todo = [], []
        for p in self.resolve_periods(periods):
            if todo:
                info, why = None, "an earlier period is made again"
            else:
                try:
                    info, why = self.finished(p)
                except Exception as e:                       # noqa: BLE001 - e.g. no read access
                    info, why = None, f"could not check for a finished map ({e!r})"
            if info is None:
                todo.append((p, why))
            else:
                done.append(info)
        return done, todo

    def run_areas(self, level, names=None, periods=None, as_of=None, only=None,
                  skip_existing=True):
        """One run per area (each with its own maps), then one mosaic per period when there
        are several areas and mosaic_after is on. only: rerun just these area names.
        skip_existing: areas whose maps are finished (see finished()) are not made again, so a
        rerun resumes at the first unfinished area; False makes every area again.
        -> {'success': [...], 'skipped': [...], 'failed': [...], 'mosaics': [...]}"""
        ps = self.resolve_periods(periods, as_of)
        areas = self.select_areas(level, names)
        if only:
            keep = {str(n).strip().upper() for n in only}
            areas = [(n, g) for n, g in areas if n.upper() in keep]
        self.log(f"{level}: {len(areas)} area(s), period(s) {', '.join(p.label for p in ps)}")
        success, skipped, failed = [], [], []
        for k, (name, geom) in enumerate(areas, 1):
            self.log(f"[{k}/{len(areas)}] {name}")
            try:
                r, todo = self.area_runner(name, geom), ps
                r._stage_maps = self._stage_maps             # opened once for all areas
                if skip_existing:
                    done, why = r.split_finished(ps)
                    skipped += [{"area": name, **s} for s in done]
                    if done:
                        self.log(f"  already processed, skipped: "
                                 f"{', '.join(s['period'] for s in done)}")
                    for p, reason in why:
                        self.log(f"  {p.label}: {reason}")
                    todo = [p for p, _ in why]
                    if not todo:
                        continue
                if self._fetcher is None:                    # one Earth Engine session for all
                    self._fetcher = self.fetcher
                r._fetcher = self._fetcher
                for s in r.run(todo):
                    s.pop("config", None)
                    success.append({"area": name, **s})
            except Exception as e:                           # noqa: BLE001
                self.log(f"  FAILED {name}: {e!r}")
                failed.append({"area": name, "error": repr(e)})
        self.log(f"{len(success)} map(s) made, {len(skipped)} already processed, "
                 f"{len(failed)} area(s) failed")
        mosaics = []
        if self.cfg.mosaic_after and len(areas) > 1 and self.cfg.output_target != "gcs":
            label = self.cfg.mosaic_label or ("PHILIPPINES" if level == "national"
                                              else "_".join(names or ["MOSAIC"]))
            mosaics = self.mosaic(label, [n for n, _ in areas], ps)
        return {"success": success, "skipped": skipped, "failed": failed, "mosaics": mosaics}

    def mosaic(self, label, area_names, periods):
        """Merge the areas' maps of each period into <root>/<label>/<period>/ (status + balance
        COGs and a hectares-per-class CSV). Areas without a map yet are listed as missing."""
        root = self.cfg.output_root()
        label = _safe_label(label)
        out = []
        for p in self.resolve_periods(periods):
            stems = [os.path.join(root, _safe_label(n), p.label, f"wa_{_safe_label(n)}_{p.label}")
                     for n in area_names]
            have = [s for s in stems if os.path.exists(s + "_status.tif")]
            missing = [n for n, s in zip(area_names, stems) if s not in have]
            if not have:
                out.append({"period": p.label, "error": "no area maps", "missing": missing})
                continue
            stem = os.path.join(root, label, p.label, f"wa_{label}_{p.label}")
            store.mosaic_rasters([s + "_status.tif" for s in have], stem + "_status.tif")
            store.mosaic_rasters([s + "_balance.tif" for s in have], stem + "_balance.tif")
            summ = pd.concat([pd.read_csv(s + "_summary.csv") for s in have])
            cols = [c for c in ("pixels", "hectares", "cropland_hectares",
                                "service_area_cropland_hectares", "irrigated_cropland_hectares",
                                "rainfed_cropland_hectares")
                    if c in summ.columns]
            summ = summ.groupby(["status", "class"], as_index=False)[cols].sum()
            tot = summ["hectares"].sum()
            summ["share_pct"] = (100 * summ["hectares"] / tot).round(2) if tot else 0.0
            summ.to_csv(stem + "_summary.csv", index=False)
            bs = [s + "_by_stage.csv" for s in have if os.path.exists(s + "_by_stage.csv")]
            if bs:
                pd.concat([pd.read_csv(f) for f in bs]).groupby(
                    ["growth_stage", "stage", "status", "class"], as_index=False)[
                    "cropland_hectares"].sum().to_csv(stem + "_by_stage.csv", index=False)
            m = {"period": p.label, "areas": len(have), "missing": missing,
                 "status": stem + "_status.tif", "balance": stem + "_balance.tif",
                 "summary": summ.to_dict("records")}
            if self.cfg.output_target == "both":
                m["uris"] = store.upload_files(self.gcs_client or _gcs_client(),
                                               self.cfg.gcs_bucket, self.cfg.gcs_prefix, root,
                                               [stem + "_status.tif", stem + "_balance.tif",
                                                stem + "_summary.csv"], log=self.log)
            self.log(f"  mosaic {p.label}: {len(have)} area(s) -> {stem}_status.tif")
            out.append(m)
        return out

    # ---------------------------------------------------------- quick check
    def quick_check(self, bbox, period=None, as_of=None, spinup_days=None):
        """Small bbox, in memory (no cache, no files): harmonized inputs + the daily water
        balance, spun up from field capacity. -> xarray Dataset with static layers, daily P, ET0,
        f, S, R, ET, D, I (time, y, x), and the period's status class and f_end."""
        import xarray as xr
        from shapely.geometry import box
        p = self.resolve_periods(period, as_of)[0]
        g = lonlat_to_crs(box(*bbox), self.cfg.crs)
        grid = Grid.for_bounds(g.bounds, res_in_crs(self.cfg.resolution_m, self.cfg.crs),
                               self.cfg.crs)
        if grid.width * grid.height > 512 * 512:
            raise ValueError(f"quick_check is for small areas ({grid.width} x {grid.height} px)")
        start = p.start - pd.Timedelta(days=spinup_days or self.cfg.spinup_days)
        ds = hz.harmonize_tile(self.fetcher, grid, start, p.end, self.cfg, log=self.log)
        if ds is None:
            raise ValueError("no cropland in this bbox")
        crop = self.cfg.crop_params()
        i0 = (p.start - start).days
        i1 = i0 + (p.end - p.start).days
        mask, sa, irrigated, code = self.irrigation_masks(
            grid, ds["crop_mask"].values == 1, p, ds["P"].shape[0], i0)
        stage, kc = self.stage_and_kc(grid, p, ds["P"].shape[0], i0)
        _, res = bal.run_bucket(ds["P"].values, ds["ET0"].values, ds["FC"].values,
                                ds["WP"].values, ds["SAT"].values, ds["CN"].values,
                                ds["FC"].values, kc, crop["p"], self.cfg.drainage_tau,
                                self.cfg.irrigation, periods=[(p.label, i0, i1)], trace=True,
                                irrigated=mask)
        valid = ds["crop_mask"].values == 1
        ds["service_area"] = (("y", "x"), sa.astype(np.uint8))
        ds["irrigated"] = (("y", "x"), irrigated.astype(np.uint8))
        ds["irr_evidence"] = (("y", "x"), code)
        ds["growth_stage"] = (("y", "x"), stage)
        for k, v in res["_daily"].items():
            ds[k] = (("time", "y", "x"), np.where(valid, v, np.nan))
        r = res[p.label]
        ds["f_end"] = (("y", "x"), np.where(valid, r["f_end"], np.nan))
        active = gr.active_mask(stage, self.cfg.active_stages or gr.ACTIVE_STAGES)
        ds["status"] = (("y", "x"), bal.classify(r["f_end"], crop["p"], self.cfg.severe_f, valid,
                                                 active))
        ds.attrs.update({"period": p.label, "period_start": str(p.start.date()),
                         "period_end": str((p.end - pd.Timedelta(days=1)).date()),
                         "p": crop["p"], "severe_f": self.cfg.severe_f})
        return ds


def _recorded_hash(info):
    """output_hash of a finished run, from its _run.json. Runs from before the hash was recorded:
    worked out from their settings, or None when they predate the dry / moist soil classes."""
    if "output_hash" in info:
        return info["output_hash"]
    old = info.get("config") or {}
    if "active_stages" not in old:
        return None
    known = {f.name for f in dataclasses.fields(RunConfig)}
    try:
        return RunConfig(**{k: v for k, v in old.items() if k in known}).output_hash()
    except (ValueError, TypeError, OSError):
        return None


def _gcs_client():
    from google.cloud import storage
    return storage.Client()
