"""run_areas skips the areas that are already finished, and only those."""
import json
import os

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from conftest import FakeFetcher
from test_areas_outputs import FakeGCS, _cfg, boundaries  # noqa: F401 (fixture)
from waterbalance.pipeline import Runner

P1, P2 = "20260910", "20260924"


def _run(cfg, periods=(P1,), fetcher=None, gcs=None, **kw):
    r = Runner(cfg, fetcher=fetcher or FakeFetcher(), log=lambda *a: None, gcs_client=gcs)
    res = r.run_areas("national", None, list(periods), **kw)
    key = lambda rows: [(s["area"], s["period"]) for s in rows]          # noqa: E731
    return key(res["success"]), key(res["skipped"]), res


def _json_path(tmp_path, area, period=P1):
    return tmp_path / "out" / area / period / f"wa_{area}_{period}_run.json"


def _edit(path, fn):
    info = json.loads(path.read_text())
    fn(info)
    path.write_text(json.dumps(info))


def _all(p=P1):
    return [(a, p) for a in ("ALPHA", "BETA", "GAMMA")]


class Interrupted(FakeFetcher):
    """The session dies (not an ordinary error) when it reaches the second area."""

    def static(self, grid):
        if grid.bounds[0] > 120.93:
            raise KeyboardInterrupt
        return super().static(grid)


def test_resumes_after_an_interruption(tmp_path, boundaries):  # noqa: F811
    cfg = _cfg(tmp_path, boundaries)
    with pytest.raises(KeyboardInterrupt):
        _run(cfg, fetcher=Interrupted())
    assert _json_path(tmp_path, "ALPHA").exists() and not _json_path(tmp_path, "BETA").exists()
    before = os.stat(_json_path(tmp_path, "ALPHA")).st_mtime_ns

    made, skipped, res = _run(cfg)
    assert made == [("BETA", P1), ("GAMMA", P1)] and skipped == [("ALPHA", P1)]
    assert os.stat(_json_path(tmp_path, "ALPHA")).st_mtime_ns == before
    assert res["mosaics"][0]["areas"] == 3                       # skipped areas are in the mosaic
    s = res["skipped"][0]
    assert os.path.exists(s["outputs"]["status"]) and s["summary"][0]["class"]

    fetcher = FakeFetcher()
    made, skipped, _ = _run(cfg, fetcher=fetcher)
    assert made == [] and skipped == _all()
    assert not fetcher.static_calls and not fetcher.daily_calls
    assert _run(cfg, skip_existing=False)[0] == _all()


def test_unfinished_outputs_are_made_again(tmp_path, boundaries):  # noqa: F811
    cfg = _cfg(tmp_path, boundaries, mosaic_after=False)
    _run(cfg)
    _json_path(tmp_path, "ALPHA").write_text('{"aoi": "ALP')                      # cut off
    _edit(_json_path(tmp_path, "BETA"), lambda i: i.update(failed_tiles={"r0_c0": "boom"}))
    os.remove(str(_json_path(tmp_path, "GAMMA")).replace("_run.json", "_balance.tif"))
    assert _run(cfg)[0] == _all()
    assert _run(cfg)[1] == _all()


def test_changed_settings(tmp_path, boundaries):  # noqa: F811
    _run(_cfg(tmp_path, boundaries, mosaic_after=False))
    # not part of the result: still finished
    assert _run(_cfg(tmp_path, boundaries, mosaic_after=False, tile_workers=2))[1] == _all()
    assert _run(_cfg(tmp_path, boundaries, mosaic_after=False, severe_f=0.3))[0] == _all()
    assert _run(_cfg(tmp_path, boundaries, mosaic_after=False, severe_f=0.3, crop="rice"))[0] == _all()


def test_runs_from_before_the_hash_was_recorded(tmp_path, boundaries):  # noqa: F811
    cfg = _cfg(tmp_path, boundaries, mosaic_after=False)
    _run(cfg)
    _edit(_json_path(tmp_path, "ALPHA"), lambda i: i.pop("output_hash"))

    def before_soil_classes(i):
        i.pop("output_hash")
        i["config"].pop("active_stages")
    _edit(_json_path(tmp_path, "BETA"), before_soil_classes)
    made, skipped, _ = _run(cfg)
    assert made == [("BETA", P1)] and skipped == [("ALPHA", P1), ("GAMMA", P1)]


def test_periods(tmp_path, boundaries):  # noqa: F811
    cfg = _cfg(tmp_path, boundaries, mosaic_after=False)
    _run(cfg)
    made, skipped, _ = _run(cfg, (P1, P2))
    assert made == _all(P2) and skipped == _all(P1)              # a new period: only that one
    os.remove(_json_path(tmp_path, "BETA", P1))                  # P2 starts from P1's soil state
    made, skipped, _ = _run(cfg, (P1, P2))
    assert made == [("BETA", P1), ("BETA", P2)] and len(skipped) == 4


def test_newer_growth_stage_folder(tmp_path, boundaries):  # noqa: F811
    root = tmp_path / "growth_stage"

    def folder(date):
        (root / date).mkdir(parents=True)
        with rasterio.open(root / date / "rice_X_202608.tiff", "w", driver="GTiff", width=100,
                           height=100, count=1, dtype="int16", nodata=-1, crs="EPSG:4326",
                           transform=from_origin(120.8, 16.1, 0.01, 0.01)) as d:
            d.write(np.full((100, 100), 2, np.int16), 1)
    folder("2026-08-31")
    cfg = _cfg(tmp_path, boundaries, growth_stage_dir=str(root), mosaic_after=False)
    _run(cfg)
    folder("2026-10-31")                                         # after the period: not used
    assert _run(cfg)[1] == _all()
    folder("2026-09-15")
    assert _run(cfg)[0] == _all()


class ReadableGCS(FakeGCS):
    """FakeGCS that keeps the uploaded bytes and can read them back."""

    def bucket(self, name):
        objects = self.objects

        class Blob:
            def __init__(self, n):
                self.name = n

            def upload_from_filename(self, path):
                with open(path, "rb") as fh:
                    objects[self.name] = fh.read()

            def exists(self):
                return self.name in objects

            def download_as_bytes(self):
                return objects[self.name]

        class B:
            def blob(self, n):
                return Blob(n)
        return B()


@pytest.mark.parametrize("target", ["gcs", "both"])
def test_cloud_storage(tmp_path, boundaries, target):  # noqa: F811
    gcs = ReadableGCS()
    cfg = _cfg(tmp_path, boundaries, output_target=target, gcs_bucket="bkt", gcs_prefix="wa",
               drive_root=str(tmp_path / "drive"), mosaic_after=False)
    first = _run(cfg, gcs=gcs)[2]["success"]
    del gcs.objects[f"wa/BETA/{P1}/wa_BETA_{P1}_run.json"]       # upload cut off
    made, skipped, res = _run(cfg, gcs=gcs)
    assert made == [("BETA", P1)] and skipped == [("ALPHA", P1), ("GAMMA", P1)]
    assert res["skipped"][0]["uris"] == first[0]["uris"] and res["skipped"][0]["summary"]
