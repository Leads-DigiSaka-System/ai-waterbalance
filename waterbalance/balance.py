"""Stage 2: daily root-zone water balance and water availability f.

Per pixel, per day (all mm):

  1. irrigation (irrigation='auto', or 'service_area' / 'observed' inside the `irrigated` mask):
                 if f < 1 - p at the start of the day, I = FC - S
  2. runoff      R = SCS curve number runoff of P (I is applied to the field, not run off)
  3. infiltrate  S += P - R + I;  water above saturation runs off as well (R += S - SAT)
  4. drainage    D = tau * (S - FC) when S > FC
  5. ET          ETc = Ks * Kc * ET0, Ks = min(1, f / (1 - p)), limited to S - WP
  6. f           (S - WP) / (FC - WP)   at the end of the day

so  dS = P + I - R - ET - D  holds exactly every day and over every period
(the user's P - R - ET = dS, plus irrigation and deep drainage).

Per period:  sums of P, I, R, ET, D;  dS = S_end - S_start;  f at the period end, its minimum,
and the days with f < 1 - p (crop stress). Status class from f at the period end:

    4  surplus           f > 1          wetter than field capacity (draining / waterlogged)
  Cells with NO ACTIVE CROP (growth stage no rice / pre-planting / harvested, see `active`):
    5  dry soil          f < 1 - p      soil too dry to plant: a delayed-planting signal, not crop stress
    6  moist soil        1 - p <= f <= 1
    3  adequate          1 - p <= f <= 1
    2  moderate deficit  severe_f <= f < 1 - p
    1  severe deficit    f < severe_f
   -1  no data           not cropland / no soil data / outside the area
"""
from __future__ import annotations

import numpy as np

STATUS = {-1: "no data", 1: "severe deficit", 2: "moderate deficit", 3: "adequate", 4: "surplus",
          5: "dry soil (no active crop)", 6: "moist soil (no active crop)"}
SURPLUS_EPS = 0.01


def scs_runoff(p, cn):
    """SCS-CN daily runoff, mm (Ia = 0.2 S)."""
    p = np.asarray(p, dtype=np.float64)
    s = 25400.0 / np.asarray(cn, dtype=np.float64) - 254.0
    ia = 0.2 * s
    q = np.where(p > ia, (p - ia) ** 2 / (p + 0.8 * s), 0.0)
    return q


def availability(s, fc, wp):
    return (s - wp) / np.maximum(fc - wp, 1e-6)


def classify(f, p, severe_f=0.25, valid=None, active=None):
    """Status codes (see module doc). active: (h, w) bool, False where no crop is growing
    (those cells get 5 / 6 instead of 1 / 2 / 3; surplus stays 4). None = every cell active."""
    f = np.asarray(f, dtype=np.float64)
    cls = np.full(f.shape, -1, dtype=np.int16)
    ok = np.isfinite(f) if valid is None else (np.isfinite(f) & valid)
    adequate_from = 1.0 - p
    cls[ok & (f < severe_f)] = 1
    cls[ok & (f >= severe_f) & (f < adequate_from)] = 2
    cls[ok & (f >= adequate_from)] = 3
    cls[ok & (f > 1.0 + SURPLUS_EPS)] = 4
    if active is not None:
        idle = ok & ~np.asarray(active, bool) & (cls != 4)
        cls[idle & (f < adequate_from)] = 5
        cls[idle & (f >= adequate_from)] = 6
    return cls


def run_bucket(P, ET0, FC, WP, SAT, CN, S0, kc, p, tau=0.5, irrigation="none", periods=(),
               trace=False, irrigated=None):
    """
    P, ET0     (t, h, w) mm/day
    FC, WP, SAT, CN, S0  (h, w)
    periods    [(label, i0, i1)]: day indices [i0, i1) to summarise
    kc         crop coefficient: a number, (h, w), or (t, h, w) to change it day by day
    irrigation 'none' | 'auto' (every cell) | 'service_area' / 'observed' (cells where
               `irrigated` is True)
    irrigated  (h, w) bool, or (t, h, w) to change the irrigated cells day by day; needed for
               'service_area' and 'observed'
    trace      also return the daily series (for small areas / plots): the result dict then has
               '_daily' = {'f', 'S', 'R', 'ET', 'D', 'I'} each (t, h, w) float32
    -> (S_end (h, w), {label: dict of (h, w) arrays})
    """
    if irrigation not in ("none", "auto", "service_area", "observed"):
        raise ValueError("irrigation must be 'none', 'auto', 'service_area' or 'observed'")
    if irrigation in ("service_area", "observed"):
        if irrigated is None:
            raise ValueError(f"irrigation='{irrigation}' needs the irrigated mask")
        irr_cells = np.asarray(irrigated, dtype=bool)
        if irr_cells.ndim == 3 and irr_cells.shape[0] != P.shape[0]:
            raise ValueError("a daily irrigated mask needs one layer per day")
    elif irrigation == "auto":
        irr_cells = np.ones(FC.shape, dtype=bool)
    else:
        irr_cells = None
    kc = np.asarray(kc, dtype=np.float64)
    if kc.ndim == 3 and kc.shape[0] != P.shape[0]:
        raise ValueError("a daily kc needs one layer per day")
    fc = FC.astype(np.float64)
    wp = WP.astype(np.float64)
    sat = np.maximum(SAT.astype(np.float64), fc)
    s = np.clip(S0.astype(np.float64), wp, sat)
    stress_f = 1.0 - p
    nt = P.shape[0]

    acc = {}
    for label, i0, i1 in periods:
        if not (0 <= i0 < i1 <= nt):
            raise ValueError(f"period {label} [{i0}, {i1}) outside 0..{nt}")
        z = np.zeros_like(fc)
        acc[label] = {"i0": i0, "i1": i1, "P": z.copy(), "I": z.copy(), "R": z.copy(),
                      "ET": z.copy(), "D": z.copy(), "stress_days": z.copy(),
                      "f_min": np.full_like(fc, np.inf), "S_start": None}

    daily = None
    if trace:
        daily = {k: np.full(P.shape, np.nan, np.float32) for k in ("f", "S", "R", "ET", "D", "I")}

    for t in range(nt):
        for a in acc.values():
            if t == a["i0"]:
                a["S_start"] = s.copy()

        pt = np.nan_to_num(P[t].astype(np.float64), nan=0.0)
        e0 = np.nan_to_num(ET0[t].astype(np.float64), nan=0.0)

        irr = np.zeros_like(s)
        if irr_cells is not None:
            cells = irr_cells[t] if irr_cells.ndim == 3 else irr_cells
            need = cells & (availability(s, fc, wp) < stress_f)
            irr = np.where(need, np.maximum(fc - s, 0.0), 0.0)

        r = scs_runoff(pt, CN)
        s = s + pt - r + irr
        excess = np.maximum(s - sat, 0.0)
        r = r + excess
        s = s - excess

        d = np.where(s > fc, tau * (s - fc), 0.0)
        s = s - d

        f_now = availability(s, fc, wp)
        ks = np.clip(f_now / stress_f, 0.0, 1.0) if stress_f > 0 else np.ones_like(s)
        kc_t = kc[t] if kc.ndim == 3 else kc
        et = np.minimum(ks * kc_t * e0, np.maximum(s - wp, 0.0))
        s = s - et

        f = availability(s, fc, wp)
        if daily is not None:
            for k, v in (("f", f), ("S", s), ("R", r), ("ET", et), ("D", d), ("I", irr)):
                daily[k][t] = v
        for a in acc.values():
            if a["i0"] <= t < a["i1"]:
                a["P"] += pt
                a["I"] += irr
                a["R"] += r
                a["ET"] += et
                a["D"] += d
                a["stress_days"] += f < stress_f
                a["f_min"] = np.minimum(a["f_min"], f)
        for a in acc.values():
            if t == a["i1"] - 1:
                a["S_end"] = s.copy()
                a["f_end"] = f.copy()

    out = {}
    for label, a in acc.items():
        res = {k: a[k].astype(np.float32) for k in ("P", "I", "R", "ET", "D", "stress_days",
                                                    "f_min", "S_end", "f_end")}
        res["S_start"] = a["S_start"].astype(np.float32)
        res["dS"] = (a["S_end"] - a["S_start"]).astype(np.float32)
        res["residual"] = (a["P"] + a["I"] - a["R"] - a["ET"] - a["D"]
                           - (a["S_end"] - a["S_start"])).astype(np.float32)
        out[label] = res
    if daily is not None:
        out["_daily"] = daily
    return s.astype(np.float32), out
