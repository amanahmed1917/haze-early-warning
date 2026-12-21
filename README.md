# Haze early warning for Singapore schools

**Question:** can Singapore schools get useful advance warning of unhealthy haze (PSI above 100)?

**Answer:** use a two-day forecast as a **probability-based planning aid, not as an automatic rule that cancels outdoor activities**.

**Honest finding:** the model ranks haze *seasons* well but cannot rank individual *days* within a season.
- **Whole year:** in the sealed 2026 test it scored AUC 0.962 across the year. A calendar-only baseline scored 0.976, higher than the model.
- **Inside September:** every 2026 haze day fell in September, and there the model scored 0.462 against the calendar's 0.579.
- **As a cancel rule:** at a cost ratio of r = 20 the rule flagged all 28 of 28 September days. That is the rule failing to tell days apart, not succeeding.
- **Over 2016–2025:** the same rule would have cancelled about 7.5 days a year to catch 2 of 8 episode onsets.

The cost ratio r is **hypothetical**: a school's value judgement, not data.

All figures above come from [`data/headline_numbers.json`](data/headline_numbers.json). There, each one is matched to the run-log line that printed it. The 7.5 a year is a labelled *derived* figure, and its formula and inputs are listed in that JSON.

This project originated as SMU IS630 coursework.

## What is here

| Path | What it is |
|---|---|
| `index.qmd`, `report.qmd`, `slides.qmd`, `dashboard.qmd` | The website: landing page, full report, 10-slide deck, interactive dashboard (Quarto) |
| `slides.pdf` | The deck as a PDF |
| `figures/` | The 10 charts, drawn by `make_charts.py` |
| `data/` | The data files the pages use; see [`data/DATA_DICTIONARY.md`](data/DATA_DICTIONARY.md) |
| `data/headline_numbers.json` | Every headline number, with its run-log source and PASS / DERIVED status |
| `analysis/` | The original analysis code (`src/`), audit scripts and final run logs (`audit/runlogs/`). Kept as evidence; the pages do not re-run it |
| `notebooks/` | A demo notebook from the original analysis |
| `make_*.py`, `_numbers.py` | The scripts that build the public data, checks, charts and dashboard data |
| `A3-walkthrough.md` | A plain-English walk through every stage, with interview questions |

## How to run

You need Python 3.13 and [Quarto](https://quarto.org/) 1.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r analysis/requirements.txt jupyter
python -m ipykernel install --user --name haze-early-warning
```

Build everything from the files in `data/` (each script stops with an error if a check fails):

```bash
python make_haze_daily.py        # data/haze_daily.csv
python make_numbers.py           # checks every number against the run logs -> data/headline_numbers.json
python make_charts.py            # figures/
python make_dashboard_data.py    # data/dashboard_data.json, checked against runlog 08_step8
export QUARTO_PYTHON="$(which python)"
quarto render                    # the website, in _site/
```

The Quarto pages run on the `haze-early-warning` kernel, which the `ipykernel install` line above registers.

To preview the site, run `quarto preview`. `slides.pdf` was printed from `_site/slides.html?print-pdf` with headless Chrome.

The original analysis can be re-run with `bash analysis/run_all.sh`, but read these notes first:
- It needs the raw-data fetch step, which isn't included.
- Its Bayesian step (`step7`) takes about 30 to 40 minutes.
- Fetching 2026 fire data needs a free NASA FIRMS MAP_KEY. The fetch script reads it from `.secrets/firms.env`, which is ignored by git and must never be committed.

## Data sources and licences

I read each licence at its source in December 2026. The quotes are short extracts.

| Source | Used for | Licence and what it asks |
|---|---|---|
| **NEA via data.gov.sg**: *Historical 24-hr PSI* and *Historical 1-hr PM2.5* datasets | Haze outcome (PSI) and PM2.5 | **Singapore Open Data Licence v1.0.** Permits use "whether commercially or non-commercially". It asks for "a conspicuous notice acknowledging the source of the datasets and including a link" to the licence, and forbids suggesting "any official status". <https://data.gov.sg/open-data-licence> |
| **NASA FIRMS**: VIIRS S-NPP active fires (standard processing to 30 Jun 2026, near-real-time after) | Daily fire counts | NASA "promotes full and open sharing of data", and asks that FIRMS be cited as "NASA FIRMS". <https://www.earthdata.nasa.gov/data/tools/firms/faq> |
| **ERA5 reanalysis via Open-Meteo** (archive API) | Wind and rain | **Open-Meteo: CC BY 4.0.** You "must include a link next to any location Open-Meteo data are displayed". <https://open-meteo.com/en/licence>. **ERA5: Licence to Use Copernicus Products.** It requires a notice such as "Contains modified Copernicus Climate Change Service information [Year]" and a statement that the EC and ECMWF are not responsible for its use. <https://apps.ecmwf.int/datasets/licences/copernicus/> |
| **NOAA**: ONI El Niño index (CPC) and Dipole Mode Index (PSL) | Climate context in the regression | NOAA PSL: "in the public domain, unless specifically annotated otherwise". It asks for the acknowledgement "Data/image provided by the NOAA/OAR/PSL, Boulder, Colorado, USA". <https://psl.noaa.gov/disclaimer/>. CPC is part of the National Weather Service, whose pages are "in the public domain". <https://www.weather.gov/disclaimer> |

**Required notices**
- **NEA:** contains information from NEA's *Historical 24-hr PSI* and *Historical 1-hr PM2.5* datasets, obtained from data.gov.sg and made available under the terms of the [Singapore Open Data Licence version 1.0](https://data.gov.sg/open-data-licence).
- **Open-Meteo:** [Weather data by Open-Meteo.com](https://open-meteo.com/), under CC BY 4.0. Hourly values were aggregated to daily values for this project.
- **Copernicus:** contains modified Copernicus Climate Change Service information 2026. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.
- **NASA:** fire detections from NASA FIRMS (<https://earthdata.nasa.gov/firms>), part of the NASA Earth Science Data and Information System (ESDIS).
- **NOAA:** data provided by the NOAA/OAR/PSL, Boulder, Colorado, USA, from their website at <https://psl.noaa.gov/>, and by NOAA CPC. NOAA material is not subject to copyright protection.
- **Endorsement:** none of these sources endorses this project.

The same notices appear in the website footer and on the data slide.

The data.gov.sg example notice includes an access date. The run logs don't record when the data were downloaded. The record runs to 27 October 2026.

## Tools

Python (pandas, NumPy, SciPy, statsmodels, scikit-learn, PyMC, ArviZ, matplotlib), Quarto with Observable JS and Observable Plot, headless Chrome for the PDF, and Claude Code.
