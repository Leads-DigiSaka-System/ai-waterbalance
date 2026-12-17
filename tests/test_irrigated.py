"""Irrigation service areas (NIA RIS / NIS polygons): loading, masks, model and outputs."""
import numpy as np
import pandas as pd
import pytest
import rasterio


from conftest import FLOODED_NORTH_OF, FakeFetcher
from waterbalance import balance as bal
from waterbalance.config import RunConfig
from waterbalance.grid import Grid, res_in_crs
from waterbalance.irrigated import ServiceAreas, classify_evidence, fingerprint, list_files
from waterbalance.pipeline import Runner

BBOX = [120.90, 15.60, 120.93, 15.63]
SERVICE = (120.900, 15.600, 120.910, 15.630)          # west third of BBOX (inside the cropland half)


@pytest.fixture
def nia_folder(tmp_path):
    """Two regional GeoPackages in sub-folders, like nia_services/<region>/<region>.gpkg; the
    second one in UTM to check reprojection."""
    import geopandas as gpd
    from shapely.geometry import box
    root = tmp_path / "nia_services"
    a = root / "region_A"
    b = root / "region_B"
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    gpd.GeoDataFrame({"ris_name": ["WEST RIS"]}, geometry=[box(*SERVICE)], crs="EPSG:4326") \
        .to_file(a / "region_A.gpkg", layer="ris_service_area", driver="GPKG")
    gpd.GeoDataFrame({"ris_name": ["FAR RIS"]}, geometry=[box(121.5, 16.0, 121.6, 16.1)],
                     crs="EPSG:4326").to_crs(32651) \
        .to_file(b / "region_B.gpkg", layer="ris_service_area", driver="GPKG")
    (root / "region_A.zip").write_bytes(b"not a vector file")      # ignored
    return str(root)


def _cfg(tmp_path, **kw):
    d = dict(bbox=BBOX, aoi_label="TEST", tile_px=16, tile_workers=1, spinup_days=120,
             work_dir=str(tmp_path / "work"), output_dir=str(tmp_path / "out"))
    d.update(kw)
    return RunConfig(**d)


# ------------------------------------------------------------------ loading
def test_folder_is_searched_recursively(nia_folder):
    files = list_files(nia_folder)
    assert [f.rsplit("/", 1)[-1] for f in files] == ["region_A.gpkg", "region_B.gpkg"]
    sa = ServiceAreas(nia_folder, "EPSG:4326")
    assert len(sa) == 2 and sa.gdf.crs.to_epsg() == 4326
    assert sa.gdf.total_bounds[2] == pytest.approx(121.6, abs=1e-6)  # UTM file reprojected


def test_missing_path_fails_loudly(tmp_path):
    with pytest.raises(FileNotFoundError):
        list_files(str(tmp_path / "nope.gpkg"))
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        list_files(str(tmp_path / "empty"))


def test_mask_uses_cell_centres(nia_folder):
    sa = ServiceAreas(nia_folder, "EPSG:4326")
    g = Grid.for_bounds(BBOX, res_in_crs(100, "EPSG:4326"), "EPSG:4326")
    m = sa.mask(g)
    inside = (((g.ys > SERVICE[1]) & (g.ys < SERVICE[3]))[:, None]
              & ((g.xs > SERVICE[0]) & (g.xs < SERVICE[2]))[None, :])
    assert inside.any() and (m == inside).all()
    far = Grid.for_bounds((122.0, 17.0, 122.01, 17.01), g.res, g.crs)
    assert not sa.mask(far).any()


def test_config_validation(tmp_path, nia_folder):
    with pytest.raises(ValueError, match="irrigated_path"):
        _cfg(tmp_path, irrigation="service_area")
    with pytest.raises(ValueError, match="irrigation must be"):
        _cfg(tmp_path, irrigation="sometimes")
    # the polygons are part of the model only when they drive irrigation
    a = _cfg(tmp_path, irrigation="service_area", irrigated_path=nia_folder).model_hash()
    b = _cfg(tmp_path, irrigation="none", irrigated_path=nia_folder).model_hash()
    assert a != b and b == _cfg(tmp_path).model_hash()
    assert fingerprint(nia_folder) == fingerprint(nia_folder)


# ------------------------------------------------------------------ model
def test_bucket_irrigates_only_inside_service_areas():
    h, w, nt = 2, 3, 60
    fc, wp, sat = np.full((h, w), 180.0), np.full((h, w), 80.0), np.full((h, w), 280.0)
    P = np.zeros((nt, h, w), np.float32)
    ET0 = np.full((nt, h, w), 5.0, np.float32)
    irrigated = np.zeros((h, w), bool)
    irrigated[:, 0] = True
    _, res = bal.run_bucket(P, ET0, fc, wp, sat, np.full((h, w), 78.0), fc, 1.0, 0.5,
                            irrigation="service_area", irrigated=irrigated,
                            periods=[("last", nt - 14, nt)])
    r = res["last"]
    assert (r["I"][:, 0] > 0).all() and (r["I"][:, 1:] == 0).all()
    assert (r["f_min"][:, 0] > 0.4).all() and (r["f_end"][:, 1:] < 0.25).all()
    assert np.abs(r["residual"]).max() < 1e-3
    with pytest.raises(ValueError, match="irrigated mask"):
        bal.run_bucket(P, ET0, fc, wp, sat, np.full((h, w), 78.0), fc, 1.0, 0.5,
                       irrigation="service_area")


# ------------------------------------------------------------------ pipeline
def _read(path, band=None):
    with rasterio.open(path) as src:
        if band is None:
            return src.read(1)
        return src.read(list(src.descriptions).index(band) + 1)


def test_service_area_run_keeps_irrigated_cropland_out_of_deficit(tmp_path, nia_folder):
    # dry since August: rainfed cropland is in deficit by late September
    r = Runner(_cfg(tmp_path, irrigation="service_area", irrigated_path=nia_folder),
               fetcher=FakeFetcher(), log=lambda *a: None)
    grid, _, _ = r.tiles()
    s = r.run(["20260924"])[0]
    assert s["irrigation"] == "service_area"
    assert s["irrigated_files"] == ["region_A.gpkg", "region_B.gpkg"]

    status = _read(s["outputs"]["status"])
    irr = _read(s["outputs"]["balance"], "irrigated")
    I = _read(s["outputs"]["balance"], "I")
    crop = status != -1
    inside = crop & (irr == 1)
    outside = crop & (irr == 0)
    assert inside.any() and outside.any()
    assert (status[inside] == 3).all() and (I[inside] > 0).all()
    assert np.isin(status[outside], [1, 2]).all() and (I[outside] == 0).all()

    summ = pd.read_csv(s["outputs"]["summary"]).set_index("status")
    assert summ.loc[3, "irrigated_cropland_hectares"] > 0
    assert summ.loc[[1, 2], "irrigated_cropland_hectares"].sum() == 0
    assert np.allclose(summ["irrigated_cropland_hectares"] + summ["rainfed_cropland_hectares"],
                       summ["cropland_hectares"], atol=0.05)


def test_polygons_only_split_the_outputs_when_rainfed(tmp_path, nia_folder):
    r = Runner(_cfg(tmp_path, irrigation="none", irrigated_path=nia_folder),
               fetcher=FakeFetcher(), log=lambda *a: None)
    s = r.run(["20260924"])[0]
    assert _read(s["outputs"]["balance"], "I")[np.isfinite(_read(s["outputs"]["balance"], "I"))].max() == 0
    summ = pd.read_csv(s["outputs"]["summary"])
    assert summ["service_area_cropland_hectares"].sum() > 0         # reported, not irrigated
    assert summ["irrigated_cropland_hectares"].sum() == 0
    assert (summ.loc[summ["status"].isin([3, 4]), "service_area_cropland_hectares"] == 0).all()


def test_quick_check_has_the_mask(tmp_path, nia_folder):
    r = Runner(_cfg(tmp_path, irrigation="service_area", irrigated_path=nia_folder),
               fetcher=FakeFetcher(), log=lambda *a: None)
    ds = r.quick_check((120.90, 15.60, 120.92, 15.62), "20260924", spinup_days=60)
    irr = ds["service_area"].values == 1
    assert (ds["irrigated"].values == ds["service_area"].values).all()
    assert irr.any() and (~irr).any()
    total_i = ds["I"].sum("time").values
    assert total_i[irr & (ds["status"].values != -1)].min() > 0


# ------------------------------------------------------------------ satellite evidence ('observed')
def test_classify_evidence():
    cfg = RunConfig(irrigation="observed")
    nan = np.nan
    ev = {"s2_n":     np.array([3, 3, 3, 0, 0, 3]),
          "ndvi_max": np.array([0.2, 0.7, 0.7, nan, nan, 0.3]),
          "lswi_max": np.array([0.4, 0.3, 0.0, nan, nan, 0.1]),
          "s2_flood": np.array([0.8, 0.0, 0.0, nan, nan, 0.0]),
          "s1_n":     np.array([0, 0, 0, 2, 2, 2]),
          "s1_flood": np.array([nan, nan, nan, 0.9, 0.0, 0.0])}
    code, irrigated = classify_evidence(ev, cfg)
    # S2 flooded | green+moist | green but dry canopy | S1 flooded under cloud | cloud | bare
    assert code.tolist() == [1, 2, 0, 1, 3, 0]
    assert irrigated.tolist() == [True, True, False, True, True, False]
    _, strict = classify_evidence(ev, RunConfig(irrigation="observed", evidence_unknown="rainfed"))
    assert strict.tolist() == [True, True, False, True, False, False]
    code, _ = classify_evidence(ev, cfg, candidates=np.array([True] * 5 + [False]))
    assert code[-1] == -1


def test_bucket_takes_a_daily_mask():
    h, w, nt = 1, 2, 40
    fc, wp, sat = np.full((h, w), 180.0), np.full((h, w), 80.0), np.full((h, w), 280.0)
    mask = np.zeros((nt, h, w), bool)
    mask[20:] = True                                  # irrigation only from day 20
    _, res = bal.run_bucket(np.zeros((nt, h, w)), np.full((nt, h, w), 5.0), fc, wp, sat,
                            np.full((h, w), 78.0), fc, 1.0, 0.5, irrigation="observed",
                            irrigated=mask, periods=[("a", 0, 20), ("b", 20, nt)])
    assert res["a"]["I"].max() == 0 and res["b"]["I"].min() > 0
    with pytest.raises(ValueError, match="one layer per day"):
        bal.run_bucket(np.zeros((nt, h, w)), np.full((nt, h, w), 5.0), fc, wp, sat,
                       np.full((h, w), 78.0), fc, 1.0, 0.5, irrigation="observed",
                       irrigated=mask[:5])


def test_observed_irrigates_only_wet_or_green_service_area_cells(tmp_path, nia_folder):
    fake = FakeFetcher()
    r = Runner(_cfg(tmp_path, irrigation="observed", irrigated_path=nia_folder),
               fetcher=fake, log=lambda *a: None)
    grid, _, _ = r.tiles()
    s = r.run(["20260924"])[0]
    # evidence window: the 30 days to the period end, only for tiles with service-area cropland
    assert fake.evidence_calls
    assert {(a, b) for _, a, b in fake.evidence_calls} == {(pd.Timestamp("2026-09-08"),
                                                            pd.Timestamp("2026-10-08"))}
    status = _read(s["outputs"]["status"])
    sa = _read(s["outputs"]["balance"], "service_area") == 1
    irr = _read(s["outputs"]["balance"], "irrigated") == 1
    code = _read(s["outputs"]["balance"], "irr_evidence")
    crop = status != -1
    north = np.repeat((grid.ys > FLOODED_NORTH_OF)[:, None], grid.width, axis=1)
    wet = crop & sa & north
    dry = crop & sa & ~north
    assert wet.any() and dry.any()
    assert (irr[wet]).all() and not irr[dry].any() and not irr[crop & ~sa].any()
    assert (code[wet] == 1).all() and (code[dry] == 0).all() and (code[crop & ~sa] == -1).all()
    assert (status[wet] == 3).all()                    # got water
    assert np.isin(status[dry], [1, 2]).all()          # service area, but no water seen
    summ = pd.read_csv(s["outputs"]["summary"])
    assert 0 < summ["irrigated_cropland_hectares"].sum() < summ["service_area_cropland_hectares"].sum()
    hec = s["evidence_cropland_hectares"]
    assert hec["flooded"] > 0 and hec["dry / no evidence"] > 0

    # evidence is cached (the window is long past): a rerun fetches nothing new
    fake.evidence_calls.clear()
    Runner(_cfg(tmp_path, irrigation="observed", irrigated_path=nia_folder,
                output_dir=str(tmp_path / "out2")), fetcher=fake, log=lambda *a: None) \
        .run(["20260924"])
    assert not fake.evidence_calls


@pytest.mark.parametrize("unknown, expect", [("irrigated", True), ("rainfed", False)])
def test_observed_under_cloud_follows_evidence_unknown(tmp_path, nia_folder, unknown, expect):
    r = Runner(_cfg(tmp_path, irrigation="observed", irrigated_path=nia_folder,
                    evidence_unknown=unknown), fetcher=FakeFetcher(cloudy=True), log=lambda *a: None)
    s = r.run(["20260924"])[0]
    crop = _read(s["outputs"]["status"]) != -1
    sa = crop & (_read(s["outputs"]["balance"], "service_area") == 1)
    assert (_read(s["outputs"]["balance"], "irr_evidence")[sa] == 3).all()
    assert ((_read(s["outputs"]["balance"], "irrigated")[sa] == 1) == expect).all()


def test_observed_without_polygons_checks_all_cropland(tmp_path):
    fake = FakeFetcher()
    r = Runner(_cfg(tmp_path, irrigation="observed"), fetcher=fake, log=lambda *a: None)
    grid, _, _ = r.tiles()
    s = r.run(["20260924"])[0]
    crop = _read(s["outputs"]["status"]) != -1
    irr = _read(s["outputs"]["balance"], "irrigated") == 1
    north = np.repeat((grid.ys > FLOODED_NORTH_OF)[:, None], grid.width, axis=1)
    assert irr[crop & north].all() and not irr[crop & ~north].any()


def test_observed_settings_are_part_of_the_model(tmp_path, nia_folder):
    a = _cfg(tmp_path, irrigation="observed", irrigated_path=nia_folder)
    b = _cfg(tmp_path, irrigation="observed", irrigated_path=nia_folder, green_ndvi_min=0.6)
    assert a.model_hash() != b.model_hash()
    with pytest.raises(ValueError, match="evidence_unknown"):
        _cfg(tmp_path, evidence_unknown="maybe")
