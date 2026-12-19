"""Rice growth stages (ai-cropgrowth run folders): folder choice, resampling, stage Kc, outputs."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from conftest import FakeFetcher
from waterbalance import balance as bal
from waterbalance import growth as gr
from waterbalance.config import RunConfig
from waterbalance.grid import Grid, res_in_crs
from waterbalance.pipeline import Runner

BBOX = [120.90, 15.60, 120.93, 15.63]
SPLIT = 15.615                       # stage maps: one stage north of this latitude, another south
RES30 = 30 / 111_320


def _stage_tif(path, north, south, bounds=(120.85, 15.55, 121.00, 15.70), period="202609"):
    w, s, e, n = bounds
    width, height = int(round((e - w) / RES30)), int(round((n - s) / RES30))
    ys = n - (np.arange(height) + 0.5) * RES30
    a = np.where((ys > SPLIT)[:, None], north, south).astype(np.int16).repeat(width, axis=1)
    a[:, :3] = -1                                                  # some nodata at the edge
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height, count=1,
                       dtype="int16", nodata=-1, crs="EPSG:4326",
                       transform=from_origin(w, n, RES30, RES30)) as dst:
        dst.write(a, 1)
        dst.update_tags(period=period)


@pytest.fixture
def stage_root(tmp_path):
    """2026-09-01: reproductive everywhere; 2026-10-01: reproductive north, harvested south
    (province map + a mosaic that must win); 2026-12-01: too late for the test periods."""
    root = tmp_path / "growth_stage"
    _stage_tif(root / "2026-09-01" / "rice_A_202608.tiff", 3, 3, period="202608")
    _stage_tif(root / "2026-10-01" / "rice_A_202609.tiff", 0, 0)      # ignored: mosaic exists
    _stage_tif(root / "2026-10-01" / "mosaic" / "rice_PHILIPPINES_202609.tiff", 3, 5)
    _stage_tif(root / "2026-12-01" / "rice_A_202611.tiff", 1, 1, period="202611")
    (root / "runs").mkdir()
    (root / "notes-2026").mkdir()
    return str(root)


def _cfg(tmp_path, **kw):
    d = dict(bbox=BBOX, aoi_label="TEST", tile_px=16, tile_workers=1, spinup_days=120,
             work_dir=str(tmp_path / "work"), output_dir=str(tmp_path / "out"))
    d.update(kw)
    return RunConfig(**d)


def _read(path, band=None):
    with rasterio.open(path) as src:
        return src.read(1) if band is None else src.read(list(src.descriptions).index(band) + 1)


def test_folder_choice(stage_root):
    assert [d.isoformat() for d, _ in gr.dated_folders(stage_root)] == \
        ["2026-09-01", "2026-10-01", "2026-12-01"]
    assert gr.folder_for(stage_root, dt.date(2026, 10, 7))[0] == dt.date(2026, 10, 1)
    assert gr.folder_for(stage_root, dt.date(2026, 10, 1))[0] == dt.date(2026, 10, 1)
    assert gr.folder_for(stage_root, dt.date(2026, 8, 31)) is None
    assert gr.stage_files(stage_root + "/2026-10-01")[0].endswith("rice_PHILIPPINES_202609.tiff")
    with pytest.raises(FileNotFoundError):
        gr.dated_folders(stage_root + "/missing")


def test_stage_resampled_to_1ha(stage_root):
    maps = gr.StageMaps(stage_root + "/2026-10-01")
    assert maps.periods == {"202609"}
    g = Grid.for_bounds(BBOX, res_in_crs(100, "EPSG:4326"), "EPSG:4326")
    st = maps.stage(g)
    north = (g.ys > SPLIT + 0.001)[:, None].repeat(g.width, axis=1)
    south = (g.ys < SPLIT - 0.001)[:, None].repeat(g.width, axis=1)
    assert (st[north] == 3).all() and (st[south] == 5).all()
    far = Grid.for_bounds((122.0, 17.0, 122.01, 17.01), g.res, g.crs)
    assert (maps.stage(far) == -1).all()


def test_kc_map():
    st = np.array([[-1, 0, 1, 2], [3, 4, 5, 3]])
    kc = gr.kc_map(st, 1.1)
    assert kc.tolist() == [[1.1, 0.5, 0.5, 1.10], [1.2, 0.9, 0.5, 1.2]]
    assert gr.kc_map(st, 1.1, {3: 1.3})[1, 0] == 1.3


def test_bucket_takes_a_daily_kc():
    h, w, nt = 1, 2, 30
    fc, wp, sat = np.full((h, w), 180.0), np.full((h, w), 80.0), np.full((h, w), 280.0)
    kc = np.ones((nt, h, w))
    kc[:, :, 1] = 0.5
    _, res = bal.run_bucket(np.zeros((nt, h, w)), np.full((nt, h, w), 3.0), fc, wp, sat,
                            np.full((h, w), 78.0), fc, kc, 0.5, periods=[("a", 0, nt)])
    et = res["a"]["ET"][0]
    assert et[0] > et[1] > 0
    with pytest.raises(ValueError, match="daily kc"):
        bal.run_bucket(np.zeros((nt, h, w)), np.full((nt, h, w), 3.0), fc, wp, sat,
                       np.full((h, w), 78.0), fc, kc[:3], 0.5, periods=[("a", 0, nt)])


def test_run_uses_the_stage_of_the_period(tmp_path, stage_root):
    r = Runner(_cfg(tmp_path, crop="rice", growth_stage_dir=stage_root), fetcher=FakeFetcher(),
               log=lambda *a: None)
    grid, _, _ = r.tiles()
    s = r.run(["20260924"])[0]                           # 2026-09-24 .. 2026-10-07
    assert s["growth_stage_folder"].endswith("2026-10-01")
    assert s["growth_stage_periods"] == ["202609"]
    bal_tif = s["outputs"]["balance"]
    st, kc, et = (_read(bal_tif, b) for b in ("growth_stage", "Kc", "ET"))
    crop = _read(s["outputs"]["status"]) != -1
    north = crop & (st == 3)
    south = crop & (st == 5)
    assert north.any() and south.any()
    assert np.allclose(kc[north], 1.2) and np.allclose(kc[south], 0.5)
    assert et[north].mean() > et[south].mean()           # reproductive rice uses more water

    by = pd.read_csv(s["outputs"]["by_stage"])
    assert set(by.columns) >= {"growth_stage", "stage", "status", "class", "cropland_hectares"}
    ha = by.groupby("growth_stage")["cropland_hectares"].sum()
    assert ha[3] > 0 and ha[5] > 0 and ha[1] == 0
    total = pd.read_csv(s["outputs"]["summary"])["cropland_hectares"].sum()
    assert by["cropland_hectares"].sum() == pytest.approx(total, abs=0.1)


def test_without_a_folder_that_early_the_preset_is_kept(tmp_path, stage_root):
    r = Runner(_cfg(tmp_path, crop="rice", growth_stage_dir=stage_root), fetcher=FakeFetcher(),
               log=lambda *a: None)
    s = r.run(["20260813"])[0]                           # ends 2026-08-26: before every folder
    assert s["growth_stage_folder"] is None
    crop = _read(s["outputs"]["status"]) != -1
    assert (_read(s["outputs"]["balance"], "growth_stage")[crop] == -1).all()
    assert np.allclose(_read(s["outputs"]["balance"], "Kc")[crop], 1.1)


def test_stage_kc_can_be_switched_off_and_is_part_of_the_model(tmp_path, stage_root):
    r = Runner(_cfg(tmp_path, crop="rice", growth_stage_dir=stage_root, use_stage_kc=False),
               fetcher=FakeFetcher(), log=lambda *a: None)
    s = r.run(["20260924"])[0]
    crop = _read(s["outputs"]["status"]) != -1
    assert np.allclose(_read(s["outputs"]["balance"], "Kc")[crop], 1.1)
    assert (_read(s["outputs"]["balance"], "growth_stage")[crop] >= 3).all()   # still reported
    a = _cfg(tmp_path, growth_stage_dir=stage_root).model_hash()
    b = _cfg(tmp_path, growth_stage_dir=stage_root, stage_kc={3: 1.3}).model_hash()
    c = _cfg(tmp_path, growth_stage_dir=stage_root, use_stage_kc=False).model_hash()
    assert len({a, b, c}) == 3 and c == _cfg(tmp_path).model_hash()


def test_mosaic_merges_by_stage(tmp_path, stage_root):
    import geopandas as gpd
    from shapely.geometry import box
    path = tmp_path / "prov.gpkg"
    gpd.GeoDataFrame({"Pro_Name": ["ALPHA", "BETA"], "Reg_Name": ["X", "X"]},
                     geometry=[box(120.90, 15.60, 120.92, 15.62), box(120.92, 15.60, 120.94, 15.62)],
                     crs="EPSG:4326").to_file(path, driver="GPKG")
    r = Runner(RunConfig(aoi_path=str(path), aoi_name_col="Pro_Name", region_col="Reg_Name",
                         tile_px=16, tile_workers=1, spinup_days=60, crop="rice",
                         growth_stage_dir=stage_root, work_dir=str(tmp_path / "work"),
                         output_dir=str(tmp_path / "out")),
               fetcher=FakeFetcher(), log=lambda *a: None)
    out = r.run_areas("regional", ["X"], ["20260924"])
    m = out["mosaics"][0]
    by = pd.read_csv(m["status"].replace("_status.tif", "_by_stage.csv"))
    parts = sum(pd.read_csv(s["outputs"]["by_stage"])["cropland_hectares"].sum()
                for s in out["success"])
    assert by["cropland_hectares"].sum() == pytest.approx(parts, abs=0.1)


def test_classify_splits_crop_stress_from_dry_soil():
    f = np.array([0.1, 0.5, 0.9, 1.3, 0.1, 0.9, 1.3, 0.5])
    active = np.array([True, True, True, True, False, False, False, True])
    assert bal.classify(f, 0.2, active=active).tolist() == [1, 2, 3, 4, 5, 6, 4, 2]
    st = np.array([-1, 0, 1, 2, 3, 4, 5])
    assert gr.active_mask(st).tolist() == [True, False, False, True, True, True, False]


def test_idle_fields_are_dry_soil_not_crop_stress(tmp_path, stage_root):
    r = Runner(_cfg(tmp_path, crop="rice", growth_stage_dir=stage_root), fetcher=FakeFetcher(),
               log=lambda *a: None)
    s = r.run(["20260924"])[0]                           # dry since August
    st = _read(s["outputs"]["balance"], "growth_stage")
    status = _read(s["outputs"]["status"])
    crop = status != -1
    growing, harvested = crop & (st == 3), crop & (st == 5)
    assert np.isin(status[growing], [1, 2]).all()        # reproductive rice: crop stress
    assert (status[harvested] == 5).all()                # harvested field: dry soil
    summ = pd.read_csv(s["outputs"]["summary"]).set_index("status")
    assert summ.loc[5, "class"] == "dry soil (no active crop)" and summ.loc[5, "hectares"] > 0
    by = pd.read_csv(s["outputs"]["by_stage"])
    assert by.loc[(by["growth_stage"] == 5) & by["status"].isin([1, 2, 3]), "cropland_hectares"].sum() == 0
    r2 = Runner(_cfg(tmp_path, crop="rice", growth_stage_dir=stage_root, active_stages=[2, 3, 4, 5],
                     output_dir=str(tmp_path / "out2")), fetcher=FakeFetcher(), log=lambda *a: None)
    s2 = r2.run(["20260924"])[0]
    assert np.isin(_read(s2["outputs"]["status"])[harvested], [1, 2]).all()
