"""
Step 2b — the 2026 holdout, and the SP/NRT seam.

THE PROBLEM (red flag 8, in its full form)
------------------------------------------
FIRMS serves S-NPP in two products, and the key's availability endpoint pins
the boundary exactly:

    VIIRS_SNPP_SP   2012-01-20 .. 2026-06-30   standard processing
    VIIRS_SNPP_NRT  2026-07-01 .. today        near real time

Our holdout is 2026, and the September haze episode we most want to test on
sits entirely inside the NRT window. There is no overlap between the two
products, so they cannot be compared directly.

Worse, they do not carry the same columns:

    SP  : ... confidence, version, bright_ti5, frp, daynight, TYPE
    NRT : ... confidence, version, bright_ti5, frp, daynight          <- no type

`type` is how we exclude volcanoes, gas flares and other permanent industrial
heat sources. Without it, the NRT half of 2026 would carry a contaminant that
the other twelve years do not — and any drop in holdout score could then be
blamed on processing rather than on the model, which is precisely the
criticism we are trying to pre-empt.

THE FIX
-------
Non-vegetation thermal anomalies are STATIC. A volcano does not move; neither
does a refinery flare. So we can learn where they are from the fourteen years
of SP data that ARE labelled, and apply that as a spatial mask to the unlabelled
NRT days.

This is not the prior build's hand-drawn location filter. The mask is derived
from NASA's own classification, over the full record, and — critically — it is
VALIDATED: we hold out 2026 H1, which is SP and therefore labelled, build the
mask without it, and measure how well the mask reproduces the true `type`
filter on days we can actually check.

If the mask scores poorly, we say so and carry the contamination as a stated
limitation rather than hiding it behind a filter nobody tested.
"""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C
from fetch_fires import (assign_box, aggregate, to_wide, pass_composition,
                         classify_observation, blank_unobserved,
                         FIRE_TYPE_VEGETATION)

RAW = ROOT / "data" / "raw" / "firms"
INTERIM = ROOT / "data" / "interim"

AREA_API = ("https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
            "{key}/{source}/{bbox}/{days}/{start}")

# We request ALL OF INDONESIA, not just the four source corridors, and filter
# to the boxes locally.
#
# This is not laziness about the bbox — it is required for the outage detector
# to mean anything. The detector calls a day an outage when NOTHING reported
# anywhere, and that inference is only safe over an area large enough that a
# genuine zero is impossible. Measured on the 2013-2025 archive:
#
#     detection domain      outage days   partial days   total blanked
#     Indonesia-wide                 38             33     71  ( 1.6%)
#     our four-corridor bbox         90            394    484  (10.8%)
#
# Restricted to the corridors, quiet wet-season days masquerade as outages and
# we would blank a tenth of the record for no reason. The first 2026 run made
# exactly this mistake and blanked 33 of 273 days (12%), matching the inflated
# rate almost exactly. The domain must match the one used for 2013-2025.
BBOX_INDONESIA = "94.9,-11.1,141.1,6.1"
BBOX_CORRIDORS = "99.5,-5,117,3"
BBOX = BBOX_INDONESIA
# The area API caps a single request at 5 days ("Invalid day range.
# Expects [1..5]"), despite older documentation suggesting 10.
MAX_DAYS_PER_REQUEST = 5


def map_key() -> str:
    env = ROOT / ".secrets" / "firms.env"
    for line in env.read_text().splitlines():
        if line.startswith("FIRMS_MAP_KEY="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("FIRMS_MAP_KEY not found in .secrets/firms.env")


def fetch_api_range(source: str, start: str, end: str, key=None,
                    cache_name=None, verbose=True) -> pd.DataFrame:
    """Page the FIRMS area API over a date range, 10 days at a time."""
    key = key or map_key()
    if cache_name:
        cache = RAW / f"{cache_name}.parquet"
        if cache.exists():
            if verbose:
                print(f"    (cached) {cache.name}")
            return pd.read_parquet(cache)

    days = pd.date_range(start, end, freq="D")
    chunks, frames = [], []
    for i in range(0, len(days), MAX_DAYS_PER_REQUEST):
        blk = days[i:i + MAX_DAYS_PER_REQUEST]
        chunks.append((blk[0].strftime("%Y-%m-%d"), len(blk)))

    sess = requests.Session()
    sess.headers.update({"User-Agent": "IS630-academic-project"})
    for n, (d0, nd) in enumerate(chunks, 1):
        url = AREA_API.format(key=key, source=source, bbox=BBOX,
                              days=nd, start=d0)
        r = sess.get(url, timeout=300)
        r.raise_for_status()
        txt = r.text
        if txt.lstrip().lower().startswith(("invalid", "error")):
            raise RuntimeError(f"FIRMS API error for {d0}: {txt[:200]}")
        df = pd.read_csv(io.StringIO(txt))
        if len(df):
            frames.append(df)
        if verbose:
            print(f"    {source} {n:>3d}/{len(chunks)}  {d0}  "
                  f"+{len(df):,} rows", end="\r", flush=True)
        time.sleep(0.15)

    out = (pd.concat(frames, ignore_index=True) if frames
           else pd.DataFrame())
    if verbose:
        print(f"    {source}: {len(out):,} detections "
              f"{start} .. {end}" + " " * 25)
    if cache_name:
        out.to_parquet(RAW / f"{cache_name}.parquet", index=False)
    return out


def to_sgt(df: pd.DataFrame) -> pd.DataFrame:
    t = df["acq_time"].astype(int)
    utc = (pd.to_datetime(df["acq_date"], format="%Y-%m-%d")
           + pd.to_timedelta(t // 100, unit="h")
           + pd.to_timedelta(t % 100, unit="m"))
    out = df.copy()
    out["acq_utc"] = utc
    out["acq_sgt"] = utc + pd.Timedelta(hours=8)
    out["date"] = out["acq_sgt"].dt.normalize()
    return out


# ---------------------------------------------------------------------------
# Static non-vegetation mask
# ---------------------------------------------------------------------------
def _cells(lat, lon, deg):
    return (np.floor(np.asarray(lat, float) / deg).astype(np.int32),
            np.floor(np.asarray(lon, float) / deg).astype(np.int32))


def build_static_mask(sp: pd.DataFrame, deg: float,
                      min_det: int = 5, frac: float = 0.5) -> set:
    """Grid cells dominated by NON-vegetation detections in labelled SP data.

    A cell is masked when it has at least `min_det` labelled detections and
    more than `frac` of them are type 1/2/3. The two guards do different jobs:
    `min_det` stops a single stray volcano-classified pixel from deleting a
    whole farming cell, and `frac` keeps cells where real fires dominate even
    though a flare sits nearby.
    """
    la, lo = _cells(sp.latitude, sp.longitude, deg)
    nonveg = (sp["type"] != FIRE_TYPE_VEGETATION).to_numpy()
    df = pd.DataFrame({"la": la, "lo": lo, "nonveg": nonveg})
    g = df.groupby(["la", "lo"])["nonveg"].agg(["size", "sum"])
    sel = g[(g["size"] >= min_det) & (g["sum"] / g["size"] > frac)]
    return set(sel.index)


def apply_static_mask(df: pd.DataFrame, mask: set, deg: float) -> pd.Series:
    la, lo = _cells(df.latitude, df.longitude, deg)
    return pd.Series([(a, b) in mask for a, b in zip(la, lo)],
                     index=df.index)


def in_source_boxes(df: pd.DataFrame) -> pd.Series:
    """Detections inside any of the four source corridors.

    The mask is only ever applied to detections we actually aggregate, so it
    must be TRAINED and VALIDATED on the same footprint. A first attempt
    trained on the corridor area but validated on Indonesia-wide 2026 data,
    which drags in the volcanoes of Java, Sulawesi and Papua that the mask had
    never seen; recall collapsed from ~50% to 6.9% and the apparent count bias
    blew out to +31%. Neither number described the quantity we care about.
    """
    m = pd.Series(False, index=df.index)
    for b in C.SOURCE_BOXES:
        m |= ((df.latitude >= b.lat_min) & (df.latitude < b.lat_max)
              & (df.longitude >= b.lon_min) & (df.longitude < b.lon_max))
    return m


def validate_mask(train_sp: pd.DataFrame, test_sp: pd.DataFrame,
                  deg_options=(0.005, 0.01, 0.02, 0.05),
                  min_det_options=(2, 3, 5, 10),
                  frac_options=(0.3, 0.5, 0.7)):
    """Build the mask on `train_sp` and score it against the TRUE type filter
    on `test_sp`, which is labelled and was never used to build the mask.

    We report, on the detections the mask DROPS:
      precision — of those dropped, how many really were non-vegetation
      recall    — of the real non-vegetation detections, how many we dropped
    and, more importantly for us, the net effect on the daily count that
    actually enters the model.
    """
    truth_nonveg = (test_sp["type"] != FIRE_TYPE_VEGETATION).to_numpy()
    n_true_keep = int((~truth_nonveg).sum())
    print(f"  validation set: {len(test_sp):,} labelled SP detections, "
          f"{int(truth_nonveg.sum()):,} non-vegetation "
          f"({truth_nonveg.mean():.2%})")
    print(f"  {'cell':>7} {'minN':>5} {'frac':>5} {'cells':>7} {'prec':>7} "
          f"{'recall':>7} {'kept':>9} {'vs true':>9}  {'bias':>8} {'F0.5':>7}")
    best = None
    results = []
    for deg in deg_options:
      for min_det in min_det_options:
        for frac in frac_options:
            mask = build_static_mask(train_sp, deg, min_det, frac)
            dropped = apply_static_mask(test_sp, mask, deg).to_numpy()
            tp = int((dropped & truth_nonveg).sum())
            fp = int((dropped & ~truth_nonveg).sum())
            fn = int((~dropped & truth_nonveg).sum())
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            kept = int((~dropped).sum())
            bias = kept / n_true_keep - 1
            # F0.5 — precision weighted twice as heavily as recall.
            #
            # The two errors are not symmetric. A false positive DELETES A
            # REAL FIRE, removing signal from the predictor. A false negative
            # leaves a gas flare in, which adds a small, near-constant
            # background a regression absorbs into the intercept. Deleting
            # signal is worse than adding a constant.
            #
            # Selecting on |count bias| instead — the obvious choice — is a
            # trap: it rewards settings that over-delete real fires because
            # those deletions offset the flares we missed. Two errors
            # cancelling is not two errors fixed, and on the first run it
            # ranked the WORST-precision option best.
            b2 = 0.5 ** 2
            f = ((1 + b2) * prec * rec / (b2 * prec + rec)
                 if (prec + rec) > 0 else 0.0)
            results.append((f, deg, min_det, frac, mask, prec, rec, bias,
                            len(mask)))
    results.sort(key=lambda r: -r[0])
    for f, deg, md, fr, mask, prec, rec, bias, ncell in results[:8]:
        print(f"  {deg:>7.3f} {md:>5d} {fr:>5.1f} {ncell:>7,} {prec:>7.1%} "
              f"{rec:>7.1%} {'':>9} {'':>9}  {bias:>+7.2%} {f:>7.3f}")
    best = results[0]
    f, deg, md, fr, mask, prec, rec, bias, ncell = best
    print(f"\n  chosen: cell {deg} deg, min {md} detections, "
          f">{fr:.0%} non-vegetation")
    print(f"          F0.5 {f:.3f}, precision {prec:.1%}, recall {rec:.1%}, "
          f"residual count bias {bias:+.2%}")
    return deg, mask, prec, rec, bias


def main():
    key = map_key()
    RAW.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("FETCH 2026 — SP for Jan-Jun, NRT for Jul-Sep")
    print("=" * 76)
    # Start one day early: a detection at 2025-12-31 17:00 UTC is
    # 2026-01-01 01:00 SGT and belongs to our first holdout day.
    sp26 = fetch_api_range("VIIRS_SNPP_SP", "2025-12-31", "2026-06-30",
                           key, cache_name="api_snpp_sp_2026H1")
    nrt26 = fetch_api_range("VIIRS_SNPP_NRT", "2026-07-01", "2026-09-30",
                            key, cache_name="api_snpp_nrt_2026H2")

    print(f"\n  SP  columns: {list(sp26.columns)}")
    print(f"  NRT columns: {list(nrt26.columns)}")
    print(f"  NRT is missing: {sorted(set(sp26.columns) - set(nrt26.columns))}")

    # ---------------------------------------------------------------
    print("\n" + "=" * 76)
    print("STATIC NON-VEGETATION MASK — learn volcano/flare locations from")
    print("labelled SP data, validate on 2026 H1 which the mask never saw")
    print("=" * 76)

    # Train and validate on the SAME footprint the mask will be applied to:
    # detections inside the four source corridors, and only those.
    hist = []
    for y in range(2013, 2026):
        p = RAW / f"viirs-snpp_{y}_Indonesia.csv"
        d = pd.read_csv(p, usecols=["latitude", "longitude", "type",
                                    "confidence"])
        d = d[d.confidence.isin(C.FIRE_CONFIDENCE_KEEP)]
        hist.append(d[in_source_boxes(d)])
    hist = pd.concat(hist, ignore_index=True)
    print(f"  training detections (2013-2025 SP, inside source boxes): "
          f"{len(hist):,}")

    sp26_box = sp26[in_source_boxes(sp26)
                    & sp26.confidence.isin(C.FIRE_CONFIDENCE_KEEP)]
    deg, mask, prec, rec, bias = validate_mask(hist, sp26_box)

    # ---------------------------------------------------------------
    # What the residual bias means in the units the MODEL sees.
    #
    # A percentage error in a raw count is not the quantity that matters: the
    # predictor is log1p(daily count), so the same absolute contamination is
    # large on a quiet day and invisible on a burning one. We measure it in
    # standard deviations of the predictor itself.
    train_panel = pd.read_parquet(INTERIM / "fires_daily_2013_2025.parquet")
    lg = np.log1p(train_panel["fire_count_total"].dropna())
    sd = float(lg.std())

    # Historical non-vegetation load inside the boxes, per day. It is close to
    # a CONSTANT in absolute terms (~1,600 detections a year across the whole
    # record), which is why its SHARE looks alarming in a quiet year and
    # negligible in a burning one.
    n_years = 2026 - 2013
    nonveg_per_day = (hist["type"] != FIRE_TYPE_VEGETATION).sum() / (
        n_years * 365.25)
    residual_per_day = nonveg_per_day * (1 - rec)
    print(f"    non-vegetation detections inside boxes: "
          f"{nonveg_per_day:.1f}/day")
    print(f"    surviving the mask (1 - recall)       : "
          f"{residual_per_day:.1f}/day")
    print(f"    SD of log1p(daily fire count), training: {sd:.3f}")
    for n in (10, 100, 1000, 5000):
        d_log = np.log1p(n + residual_per_day) - np.log1p(n)
        print(f"    on a day with {n:>5,} detections: bias "
              f"{d_log:+.4f} log units = {d_log / sd:.2%} of one SD")


    # ---------------------------------------------------------------
    print("\n" + "=" * 76)
    print("APPLY — type filter for SP, static mask for NRT")
    print("=" * 76)
    sp26 = to_sgt(sp26)
    nrt26 = to_sgt(nrt26)
    sp26["confidence"] = sp26["confidence"].astype("string")
    nrt26["confidence"] = nrt26["confidence"].astype("string")

    sp_keep = sp26[sp26["type"] == FIRE_TYPE_VEGETATION].copy()
    nrt_keep = nrt26[~apply_static_mask(nrt26, mask, deg)].copy()
    nrt_keep["type"] = FIRE_TYPE_VEGETATION  # imputed, flagged below
    print(f"  SP  2026 H1: {len(sp26):,} -> {len(sp_keep):,} "
          f"after true type filter   ({1-len(sp_keep)/len(sp26):.2%} removed)")
    print(f"  NRT 2026 H2: {len(nrt26):,} -> {len(nrt_keep):,} "
          f"after static mask        ({1-len(nrt_keep)/len(nrt26):.2%} removed)")

    both = pd.concat([sp_keep, nrt_keep], ignore_index=True)
    both = assign_box(both)
    daily = aggregate(both)
    wide = to_wide(daily, "2026-01-01", "2026-09-30")

    passes = pass_composition(both)
    quality = classify_observation(passes, wide.index)
    print("\nObservation quality, 2026:")
    wide = blank_unobserved(wide, quality)

    # Flag the product seam so nothing downstream can forget it.
    wide["fire_product"] = np.where(wide.index <= "2026-06-30", "SP", "NRT")
    wide["type_filter"] = np.where(wide.index <= "2026-06-30",
                                   "nasa_type", "static_mask")

    wide.to_parquet(INTERIM / "fires_daily_2026.parquet")
    print(f"\nsaved {INTERIM / 'fires_daily_2026.parquet'}  {wide.shape}")

    meta = {"mask_cell_deg": deg, "mask_cells": len(mask),
            "mask_precision": prec, "mask_recall": rec,
            "mask_count_bias": bias}
    pd.Series(meta).to_json(INTERIM / "fires_2026_mask_meta.json")
    print(f"mask metadata -> fires_2026_mask_meta.json")
    return wide


if __name__ == "__main__":
    main()
