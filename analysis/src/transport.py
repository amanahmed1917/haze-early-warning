"""
Wind-weighted transport features.

This is the module that answers Analytical Question 2 ("does fire activity
matter more when the wind aligns?") and it is also our main answer to the
event-budget problem (red flag 11).

THE PROBLEM IT SOLVES
---------------------
We have ~91 exceedance events. Logistic regression wants roughly 10 events per
predictor, so we can afford about 9 predictors in total. Four source boxes x
three lag windows x (count, FRP) = 24 fire features. That is not affordable.

Naive fixes (drop boxes, drop windows) throw away real information. The better
fix is to combine fire activity with wind geometry into a SINGLE physically
motivated number per lag window, because that is how the physics actually
works: fires only matter to Singapore when the wind carries their smoke here.

THE GEOMETRY, AND WHY IT MATTERS
--------------------------------
Bearings from each source box to Singapore (computed in config.py):

    riau            238 km   bearing  70.8 deg  (ENE)
    s_sumatra       463 km   bearing   3.7 deg  (N)
    w_kalimantan    868 km   bearing 283.7 deg  (WNW)
    cs_kalimantan  1163 km   bearing 288.3 deg  (WNW)

Smoke from Sumatra must travel east/north-east to reach us, which needs a wind
blowing FROM the south-west. Smoke from Kalimantan must travel west-north-west,
which needs a wind blowing FROM the east-south-east.

These are OPPOSITE winds. No single "wind direction" variable can represent
both corridors, and a raw wind-direction term in a national model will average
the two effects toward zero. This is a real finding for the report, not just an
implementation detail.

CONVENTIONS — read before touching anything
-------------------------------------------
Meteorological wind direction is the direction wind comes FROM, clockwise from
true north. A "270 degree wind" is a westerly: it blows TOWARD the east.
So the direction of travel is (wind_direction + 180) mod 360.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Circular quantities
# ---------------------------------------------------------------------------
def wind_to_uv(speed, direction_deg):
    """Decompose a meteorological wind into eastward (u) and northward (v)
    components, in the same units as `speed`.

    The minus signs are not a typo. Direction is where the wind comes FROM,
    so a 270-degree (westerly) wind has u = +speed: it pushes air eastward.
    """
    theta = np.radians(np.asarray(direction_deg, dtype=float))
    spd = np.asarray(speed, dtype=float)
    u = -spd * np.sin(theta)
    v = -spd * np.cos(theta)
    return u, v


def uv_to_wind(u, v):
    """Inverse of `wind_to_uv`: returns (speed, direction_deg)."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    speed = np.hypot(u, v)
    direction = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
    return speed, direction


def daily_vector_mean(df, speed_col, dir_col, time_col="time_local"):
    """Collapse hourly wind to a daily VECTOR mean.

    Averaging degrees is wrong: the mean of 350 and 10 is 180, a wind blowing
    in exactly the opposite direction to both. We average the u and v
    components instead and recombine.

    Returns a frame with the daily resultant speed and direction, plus
    `wind_steadiness` — the ratio of the resultant speed to the mean scalar
    speed. Steadiness near 1 means the wind held one direction all day;
    near 0 means it swung around and net transport was small. A day with
    strong but swirling wind is NOT a strong transport day, and the scalar
    mean alone cannot tell you that.
    """
    d = df.copy()
    u, v = wind_to_uv(d[speed_col], d[dir_col])
    d["_u"], d["_v"] = u, v
    d["_scalar"] = np.asarray(d[speed_col], dtype=float)
    d["_date"] = pd.to_datetime(d[time_col]).dt.date

    g = d.groupby("_date").agg(
        _u=("_u", "mean"), _v=("_v", "mean"),
        _scalar=("_scalar", "mean"), _n=("_u", "size"),
    )
    res_speed, res_dir = uv_to_wind(g["_u"].to_numpy(), g["_v"].to_numpy())
    out = pd.DataFrame(
        {
            "wind_speed_resultant": res_speed,
            "wind_direction_resultant": res_dir,
            "wind_speed_scalar": g["_scalar"].to_numpy(),
            "wind_steadiness": np.where(
                g["_scalar"].to_numpy() > 0,
                res_speed / g["_scalar"].to_numpy(),
                np.nan,
            ),
            "n_hours": g["_n"].to_numpy(),
        },
        index=pd.to_datetime(g.index),
    )
    out.index.name = "date"
    return out


def circular_terms(direction_deg, prefix="wind"):
    """sin/cos encoding of a circular variable, for use as regression terms.

    Raw degrees must never enter a regression: 359 and 1 describe almost the
    same wind but sit 358 units apart numerically. The sin/cos pair restores
    the circle, and the two coefficients together describe one direction.
    """
    theta = np.radians(np.asarray(direction_deg, dtype=float))
    return pd.DataFrame({f"{prefix}_sin": np.sin(theta),
                         f"{prefix}_cos": np.cos(theta)})


def day_of_year_terms(dates, n_harmonics=2):
    """Seasonal terms (red flag 5).

    Fires and PM2.5 both peak from August to October. Without a season term
    they will correlate strongly even on days when neither caused the other,
    and the fire coefficient absorbs the shared seasonal cycle. Two harmonics
    capture an annual cycle plus the semi-annual monsoon asymmetry.
    """
    doy = pd.to_datetime(pd.Series(dates)).dt.dayofyear.to_numpy()
    out = {}
    for k in range(1, n_harmonics + 1):
        ang = 2 * np.pi * k * doy / 365.25
        out[f"doy_sin{k}"] = np.sin(ang)
        out[f"doy_cos{k}"] = np.cos(ang)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Transport alignment
# ---------------------------------------------------------------------------
def alignment(wind_direction_deg, bearing_to_sg_deg):
    """How well the wind at a source box points toward Singapore.

    Returns cos(travel_direction - bearing), in [-1, 1]:
        +1  wind blows straight at Singapore
         0  wind blows across the path
        -1  wind blows directly away

    We keep the signed value rather than an indicator because the sign is
    informative: a strongly negative alignment is positive evidence that this
    box's smoke did NOT arrive.
    """
    travel = (np.asarray(wind_direction_deg, dtype=float) + 180.0) % 360.0
    return np.cos(np.radians(travel - float(bearing_to_sg_deg)))


def transport_index(fire_count, wind_direction_deg, wind_speed,
                    bearing_to_sg_deg, distance_km,
                    use_speed=True, reference_distance_km=500.0):
    """One number per source box per day: how much smoke this box plausibly
    delivered to Singapore.

        transport = log1p(fire_count)
                    * max(0, alignment)
                    * (speed / reference_speed)        [optional]
                    * (reference_distance / distance)

    Each factor earns its place:

    log1p(fire_count)
        Fire counts are heavily right-skewed and the response is modelled on a
        log scale, so the predictor belongs on one too. log1p handles the many
        genuine zero-fire days without an arbitrary offset.

    max(0, alignment)
        Smoke blown away from Singapore does not arrive NEGATIVELY. Clipping at
        zero makes "fires burning but wind wrong" equivalent to "no fires",
        which is the physically right statement. The signed alignment is kept
        as a separate diagnostic column.

    speed
        Faster wind delivers more smoke per day and shortens the lag. Optional,
        because it also increases dispersion, so the net sign is an empirical
        question we should test rather than assume.

    1 / distance
        A crude dilution term. Smoke spreads as it travels. Riau at 238 km and
        Central Kalimantan at 1163 km should not contribute equally per fire.

    IMPORTANT: this is a kinematic index, not a dispersion model. We are
    explicitly NOT doing back-trajectory or chemical transport modelling — that
    is outside the agreed scope. The index is a FEATURE whose usefulness the
    data must demonstrate; if it does not beat raw fire counts, we report that.
    """
    fire = np.log1p(np.asarray(fire_count, dtype=float))
    align = np.clip(alignment(wind_direction_deg, bearing_to_sg_deg), 0.0, None)
    idx = fire * align * (reference_distance_km / float(distance_km))
    if use_speed:
        spd = np.asarray(wind_speed, dtype=float)
        ref_speed = 3.0  # m/s, a typical regional mean; scaling only
        idx = idx * (spd / ref_speed)
    return idx


def build_transport_features(daily, boxes, wind_level="100m", use_speed=True):
    """Build one transport column per source box, plus a national total.

    `daily` must be indexed by date and contain, for each box key `k`:
        fire_count_{k}
        wind_direction_{wind_level}_{k}
        wind_speed_{wind_level}_{k}

    Returns a frame with transport_{k}, align_{k}, and transport_total.

    Why 100 m wind by default: surface (10 m) wind is slowed and deflected by
    friction and is a poor proxy for the layer that actually carries smoke
    hundreds of kilometres. The 100 m field sits closer to the transport layer.
    The prior pipeline had only 10 m wind and wrongly recorded that the archive
    offered nothing else (red flag 4). We keep both and test which performs.
    """
    out = pd.DataFrame(index=daily.index)
    total = np.zeros(len(daily))
    for b in boxes:
        k = b.key
        wd = daily[f"wind_direction_{wind_level}_{k}"]
        ws = daily[f"wind_speed_{wind_level}_{k}"]
        fc = daily[f"fire_count_{k}"]
        out[f"align_{k}"] = alignment(wd, b.bearing_to_singapore)
        t = transport_index(
            fc, wd, ws,
            bearing_to_sg_deg=b.bearing_to_singapore,
            distance_km=b.distance_to_singapore_km,
            use_speed=use_speed,
        )
        out[f"transport_{k}"] = t
        total = total + np.nan_to_num(t, nan=0.0)

    # Any box missing (e.g. the 2022 satellite outage) must propagate as NaN,
    # not be silently treated as zero contribution.
    any_missing = daily[[f"fire_count_{b.key}" for b in boxes]].isna().any(axis=1)
    out["transport_total"] = np.where(any_missing, np.nan, total)
    return out
