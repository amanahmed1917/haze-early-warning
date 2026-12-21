# CLAUDE.md: Haze early-warning (A3)

## Project
Question: Can Singapore schools get useful advance warning of unhealthy haze?
Answer (the recommendation to lead with): a probability-based planning aid, not an automatic cancel rule.
Honest finding to always state: the model ranks seasons well but cannot rank individual days within a season.
Audience: recruiters and hiring managers for data and analytics roles in Singapore. They skim. Lead with the answer.

## Hard rules
- Never invent numbers. Every figure comes from data/ or analysis/audit/runlogs/. Computed numbers live in data/headline_numbers.json; no typed-by-hand numbers in report, slides or dashboard.
- NEVER use these as sources of numbers: any *_output.txt in a figures folder, and any docs/*.md from the source project. They hold an earlier run. The final run is the audit/runlogs files plus the data files.
- Do not re-run analysis/src/step7_* (Bayesian, 30 to 40 min) without asking.
- Never git commit, push, or run gh. The owner does it.
- Public repo: no phone, address, email, API keys, /Users/ paths, or private data.
- Do not delete files; warn before any rm, sudo, --force.
- Don't write claims about who did what. Name tools only.

## Chart rules
- One message per chart. Title is the takeaway sentence, with the number computed in code and an assert that it matches the data.
- One highlight colour (teal) on grey. Source line under every chart. Large readable text (min 12 pt at final size).
- Slate & Teal palette: teal #0f766e (highlight), slate #1f2937 (text/dark), coal #374151, mid grey #9ca3af (context series), light grey #d1d5db (grid/secondary). One accent (amber #b45309) only for a warning mark such as "rule has no OFF state".
- Label assumptions and any synthetic or hypothetical value (the cost ratio r is hypothetical, always say so).

## Headline numbers to reproduce (final run; verify each against runlogs, report PASS/FAIL)
- Record: 4,566 days, 1 Apr 2014 to 30 Sep 2026 (4,593 with the October 2026 extension to 27 Oct)
- 91 days with max regional 24-hr PSI above 100 in the 4,566 days; they form 17 episodes
- Sumatran smoke reaches Singapore within about a day; Kalimantan one to two days
- Regression R-squared about 0.48; HAC standard errors 1.77 times the naive ones
- Wind-by-fires crossover about 16 fires a day, 95% interval 7 to 29
- Two-day-ahead AUC: model 0.871 (pooled; per-year mean 0.692), climatology 0.820, strong persistence 0.883
- Decision rule at cost ratio r=20: about 7.5 cancelled days a year, 2 of 8 episode onsets caught, about 35 cancelled days per onset caught
- Sealed 2026 holdout: 239 days, 15 events, all in September. AUC whole year 0.962; inside September only 0.462; rule flagged 28 of 28 September days at r=20
- Four of the 8 testable "onsets" were ozone-driven PSI exceedances, not smoke (re-verify the AUC quoted on the 4 real onsets against the run logs before using it; if it differs, use the run log)

## Structure
data/ (haze_daily.csv, predictions, headline_numbers.json, DATA_DICTIONARY.md), analysis/ (original src, audit, run logs: evidence, not re-run), notebooks/, figures/, report.qmd, slides.qmd, dashboard.qmd, index.qmd, README.md, A3-walkthrough.md

## Slide storyline (10)
1 Title. 2 The answer first. 3 Why it matters. 4 Data. 5 Fires drive PM2.5, with delay. 6 Wind crossover. 7 Model vs calendar vs today's air. 8 As a cancel rule it doesn't pay. 9 The sealed 2026 test. 10 What to tell a school, limits, dashboard.
