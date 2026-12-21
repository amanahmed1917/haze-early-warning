"""
IS630 Haze Project — frozen configuration.

Every constant that the analysis depends on lives here. Nothing downstream
should hard-code a date, a threshold, or a bounding box.

Design decisions encoded in this file are the "frozen spec" (Gate 1). If one
changes, it changes HERE and the whole pipeline is re-run — never patched
locally in a notebook.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# 1. TIME WINDOW
# ---------------------------------------------------------------------------
# We FETCH from 2013-10-01 so that every lag (up to 14 days) and every monthly
# climate-index lag (up to 2 months) has real history behind it.
# We TRIM to 2014-04-01 only at the very end, after all lags are built.
#
# Red flag 12: the previous pipeline trimmed first and then built lags, which
# manufactured blanks in April 2014 that were never actually missing.
FETCH_START = "2013-10-01"
ANALYSIS_START = "2014-04-01"
ANALYSIS_END = "2026-09-30"

# Expected row count of the final national table, used as an assertion.
# 2014-04-01 .. 2026-09-30 inclusive = 4566 days.
EXPECTED_NATIONAL_DAYS = 4566

# Holdout. Everything from this date forward is touched EXACTLY ONCE, at the
# very end, and is never used for model selection, lag selection, or threshold
# tuning. It is produced by the SAME pipeline as the training years
# (red flag 8: the previous holdout came from a different API and filter).
HOLDOUT_START = "2026-01-01"

TZ_LOCAL = "Asia/Singapore"  # UTC+8, no DST
TZ_SOURCE = "UTC"            # Open-Meteo and FIRMS both serve UTC


# ---------------------------------------------------------------------------
# 2. SINGAPORE
# ---------------------------------------------------------------------------
SG_LAT, SG_LON = 1.3521, 103.8198

NEA_REGIONS = ["north", "south", "east", "west", "central"]

# PSI advisory bands (24-hour PSI), per NEA.
PSI_BANDS = {
    "good_moderate": (0, 100),
    "unhealthy": (101, 200),
    "very_unhealthy": (201, 300),
    "hazardous": (301, 10_000),
}

# Decision thresholds we model.
PSI_THRESHOLD_PRIMARY = 100    # the band a school actually acts on
PSI_THRESHOLD_SECONDARY = 200  # descriptive only — 6 days in 12 years

# Target-audit rule (red flag 2). A PSI exceedance is "non-haze" if no region's
# daily mean PM2.5 reached this level on that day or the day before — i.e. the
# PSI was driven by ozone or another sub-index, not by smoke.
NON_HAZE_PM25_CEILING = 40.0   # ug/m3
NON_HAZE_SWITCH_RULE = 0.10    # if >10% of exceedances are non-haze, switch
                               # the target to the PM2.5 sub-index instead


# ---------------------------------------------------------------------------
# 3. INDONESIAN SOURCE REGIONS
# ---------------------------------------------------------------------------
# Four boxes, not six provinces. Rationale: the event budget (red flag 11)
# allows roughly 9 predictors in total for ~91 exceedance events, so six
# provinces x three lag windows was never affordable. These four boxes are the
# physically distinct transport corridors to Singapore.
#
# Each box also supplies ONE weather point (its centroid) for the source-side
# wind pull that red flag 4 says is missing.

@dataclass(frozen=True)
class SourceBox:
    key: str
    name: str
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float

    @property
    def centroid(self) -> tuple[float, float]:
        return ((self.lat_min + self.lat_max) / 2,
                (self.lon_min + self.lon_max) / 2)

    @property
    def bearing_to_singapore(self) -> float:
        """Great-circle initial bearing from this box's centroid to Singapore,
        in degrees clockwise from north. This is the direction smoke must
        travel to reach us."""
        lat1, lon1 = map(math.radians, self.centroid)
        lat2, lon2 = math.radians(SG_LAT), math.radians(SG_LON)
        dlon = lon2 - lon1
        y = math.sin(dlon) * math.cos(lat2)
        x = (math.cos(lat1) * math.sin(lat2)
             - math.sin(lat1) * math.cos(lat2) * math.cos(dlon))
        return (math.degrees(math.atan2(y, x)) + 360) % 360

    @property
    def distance_to_singapore_km(self) -> float:
        lat1, lon1 = map(math.radians, self.centroid)
        lat2, lon2 = math.radians(SG_LAT), math.radians(SG_LON)
        dlat, dlon = lat2 - lat1, lon2 - lon1
        a = (math.sin(dlat / 2) ** 2
             + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2)
        return 6371.0 * 2 * math.asin(math.sqrt(a))


# These are TRANSPORT CORRIDORS, not province polygons. Provinces are not
# rectangles, and chasing their exact borders would add precision we cannot use
# — a detection 20 km either side of a provincial line takes the same path to
# Singapore. What the boxes must do is (a) cover the peat-fire belt, (b) carry
# distinct bearings and distances to Singapore, and (c) NOT OVERLAP.
#
# Intervals are half-open — [min, max) on both axes — so boxes that share an
# edge cannot both claim a detection sitting exactly on it. An earlier version
# of this file used closed intervals AND overlapping rectangles; the Kalimantan
# pair overlapped over lat [-3.1, 0.9] x lon [110.9, 114.2], which would have
# double-counted a large share of Kalimantan detections with nothing in the
# output to reveal it. assign_box() asserts non-overlap on every run.
SOURCE_BOXES: list[SourceBox] = [
    # Closest corridor and historically the dominant contributor. Riau and
    # neighbouring north-central Sumatra.
    SourceBox("riau", "Riau / north-central Sumatra",
              lat_min=-1.00, lat_max=3.00, lon_min=99.50, lon_max=104.00),
    # Jambi and South Sumatra: same broad corridor, deeper peat, further south.
    SourceBox("s_sumatra", "Jambi & South Sumatra",
              lat_min=-5.00, lat_max=-1.00, lon_min=101.00, lon_max=106.50),
    SourceBox("w_kalimantan", "West Kalimantan",
              lat_min=-3.50, lat_max=2.50, lon_min=108.50, lon_max=111.50),
    # Central and South Kalimantan: furthest, longest transport lag.
    SourceBox("cs_kalimantan", "Central & South Kalimantan",
              lat_min=-4.50, lat_max=1.00, lon_min=111.50, lon_max=117.00),
]

SOURCE_BOX_KEYS = [b.key for b in SOURCE_BOXES]


# ---------------------------------------------------------------------------
# 4. FIRE DATA
# ---------------------------------------------------------------------------
# One instrument throughout (red flag: instrument change over the record).
# VIIRS S-NPP at 375 m detects far more small fires than MODIS at 1 km, so
# mixing them manufactures a fake upward trend.
FIRE_INSTRUMENT = "VIIRS_SNPP"

# Known satellite outage: treat as MISSING, never as zero fires.
# Source: NASA PO.DAAC — S-NPP outage beginning 26 July 2022.
FIRE_OUTAGE_WINDOWS = [("2022-07-27", "2022-08-10")]

# FIRMS confidence filter. VIIRS confidence is categorical: l / n / h.
# We keep nominal and high, drop low. Low-confidence detections are dominated
# by sun glint and hot bare soil.
FIRE_CONFIDENCE_KEEP = {"n", "h"}

# Red flag 11: fire count and fire radiative power correlate at r = 0.975.
# They carry the same information. We pick ONE and log-transform it.
FIRE_PRIMARY_MEASURE = "count"   # alternative: "frp"
FIRE_TRANSFORM = "log1p"

# Lag windows, frozen (red flag: the team's windows differ from the PRD's;
# the review says keep the team's and log the change). These are the windows
# we aggregate fire activity over, relative to the issue date.
FIRE_LAG_WINDOWS = {
    "w0_3": (0, 3),    # same day to 3 days back  — Sumatra transport time
    "w4_7": (4, 7),    # 4 to 7 days back         — Kalimantan transport time
    "w8_14": (8, 14),  # 8 to 14 days back        — smouldering peat reservoir
}


# ---------------------------------------------------------------------------
# 5. WEATHER
# ---------------------------------------------------------------------------
# Red flag 4: the previous pull had Singapore only, and only 10 m wind. The
# ERA5 archive provides 100 m wind too, which is closer to the transport layer
# that actually moves smoke.
WEATHER_POINTS = {"singapore": (SG_LAT, SG_LON)} | {
    b.key: b.centroid for b in SOURCE_BOXES
}

WEATHER_HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_speed_100m",
    "wind_direction_100m",
    "boundary_layer_height",
]

# Wind direction is circular. NEVER average degrees. Always decompose to
# u = -speed * sin(theta), v = -speed * cos(theta), average those, recombine.
# (Meteorological convention: theta is the direction wind comes FROM.)


# ---------------------------------------------------------------------------
# 6. CLIMATE INDICES
# ---------------------------------------------------------------------------
# Red flag 6: ONI is a 3-month running mean CENTRED on the labelled month, and
# NOAA publishes it only after the month ends. Using month m's ONI to predict
# a day inside month m is look-ahead. Two-month lag for anything predictive.
ONI_LAG_MONTHS_PREDICTIVE = 2
ONI_LAG_MONTHS_EXPLANATORY = 1

ONI_URL = ("https://origin.cpc.ncep.noaa.gov/products/analysis_monitoring/"
           "ensostuff/detrend.nino34.ascii.txt")
DMI_URL = "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.long.data"


# ---------------------------------------------------------------------------
# 7. PREDICTION SETUPS (red flag 14)
# ---------------------------------------------------------------------------
# The reanalysis limitation is often stated backwards. Weather on day t IS
# known at issue time on day t. The problem is only weather on the TARGET day.
#
#   Setup A — honest operational setup. Only information available at issue
#             time: fires up to day t, weather up to day t, indices lagged.
#             This is what a school could actually run.
#   Setup B — "weather oracle". Setup A plus the target day's actual weather.
#             Not deployable, but it isolates how much of our error is
#             weather-forecast error versus model error. Reported as an upper
#             bound, clearly labelled.
PREDICTION_SETUPS = ("A_operational", "B_weather_oracle")

# Issue time: end of day t. The advisory goes out the evening before.
ISSUE_HOUR_LOCAL = 23

# Red flag 3 — TARGET LEAKAGE.
# The 24-hour PSI reported at hour 1 of day t+1 is an average over hours 2..24
# of day t plus hour 1 of day t+1 — i.e. it is 23/24 made of air we have
# already measured at issue time. "Max 24-hr PSI during day t+1" therefore
# partly restates day t, and 1-day-ahead skill looks excellent for free.
#
# Our response to this:
#   - PRIMARY MODELLING RESPONSE is daily-mean hourly PM2.5 on the target day.
#     Hourly PM2.5 is a within-hour measurement, so the daily mean on day t+1
#     contains ZERO data from day t. The leakage is a PSI artefact only.
#   - DECISION RESPONSE stays the PSI band, because that is what a school acts
#     on, but t+1 is ALWAYS scored against persistence and we additionally
#     report the leakage-free variant (end-of-day-t+1 24-hr PSI).
#   - HEADLINE HORIZON is t+2, where the 24-hour windows no longer overlap
#     anything observed at issue time.
FORECAST_HORIZONS = (1, 2, 3)
HEADLINE_HORIZON = 2


# ---------------------------------------------------------------------------
# 8. VALIDATION
# ---------------------------------------------------------------------------
# Red flag 9: 72% of exceedance region-days are in 2015. Leave-one-season-out
# folds that exclude 2015 learn from almost nothing, so we report EVENT COUNTS
# PER FOLD, not just scores.
# Red flag 10: haze days come in runs. Plain two-sample tests and naive OLS
# p-values overstate certainty. Newey-West is the DEFAULT, not a fallback, and
# alignment tests use block permutation.
VALIDATION_SCHEMES = ("rolling_origin", "leave_one_season_out")
EPISODE_GAP_DAYS = 3        # days joined across gaps of <= 3 days = 1 episode
BLOCK_PERMUTATION_BLOCK_DAYS = 14
NEWEY_WEST_MAXLAGS = 14

# Baselines we MUST beat, both reported every time.
BASELINES = ("persistence", "seasonal_climatology")

# Event budget (red flag 11). ~91 national exceedance events; logistic
# regression wants ~10 events per predictor.
MAX_PREDICTORS = 9


# ---------------------------------------------------------------------------
# 9. EXTERNAL VALIDATION ANCHORS
# ---------------------------------------------------------------------------
# These are independently-sourced facts. If our freshly-built pipeline does not
# reproduce them, the pipeline is wrong — not the anchor. This is the single
# most valuable QA asset we have, because it is outside our own data handling.
@dataclass(frozen=True)
class Anchor:
    key: str
    description: str
    expected: object
    source: str

ANCHORS: list[Anchor] = [
    Anchor("pm25_peak_2015_west",
           "Hourly PM2.5 in the WEST region reached 471 ug/m3 at 23:00 SGT on "
           "19 Oct 2015. Confirms the hour-ENDING timestamp convention.",
           471, "Mothership / Borneo Post news reports, Oct 2015"),
    Anchor("psi_peak_2026_central",
           "Peak 24-hour PSI in the CENTRAL region was 167 on 29 Sep 2026.",
           167, "MustShareNews, Sep 2026"),
    Anchor("n_exceedance_days_psi100",
           "National days with max regional 24-hr PSI > 100, 2014-04 to 2026-09.",
           91, "Gate 0 audit, prior review"),
    Anchor("n_exceedance_days_psi200",
           "National days with max regional 24-hr PSI > 200. All in 2015.",
           6, "Gate 0 audit, prior review"),
    Anchor("n_episodes",
           "Exceedance episodes after joining days across gaps of <= 3 days.",
           17, "Gate 0 audit, prior review"),
    Anchor("exceedance_by_year",
           "Exceedance-day counts for the heaviest years.",
           {2015: 46, 2026: 15, 2019: 11, 2014: 9},
           "Gate 0 audit, prior review"),
    Anchor("non_haze_exceedance_days",
           "PSI exceedance days that are almost certainly ozone, not smoke: "
           "every region's daily PM2.5 stayed under 40 ug/m3 on the day and "
           "the day before.",
           ["2017-03-15", "2021-02-27", "2021-03-28", "2025-11-30"],
           "Gate 0 audit, prior review"),
    Anchor("fire_outage_2022",
           "VIIRS S-NPP outage; these days must be BLANK, not zero.",
           ("2022-07-27", "2022-08-10"), "NASA PO.DAAC"),
    Anchor("fire_count_frp_correlation",
           "Pearson r between daily fire count and daily total FRP per box.",
           0.975, "Prior review, confirmed in both boxes"),
]


# ---------------------------------------------------------------------------
# 10. STAKEHOLDERS (red flag 15 — keep BOTH, the proposal names both)
# ---------------------------------------------------------------------------
STAKEHOLDERS = (
    "School sports departments and PE teachers",
    "Outdoor event organisers",
)


def summary() -> str:
    lines = ["SOURCE BOX GEOMETRY (centroid -> Singapore)", "-" * 62]
    for b in SOURCE_BOXES:
        lat, lon = b.centroid
        lines.append(
            f"{b.key:<15} centroid ({lat:6.2f}, {lon:7.2f})  "
            f"{b.distance_to_singapore_km:6.0f} km  "
            f"bearing to SG {b.bearing_to_singapore:5.1f} deg"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary())
