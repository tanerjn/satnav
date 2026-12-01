# ORBCOMM pipeline (reuses the Starlink scripts unchanged)

Satellites: ORBCOMM FM 114 / 119 / 105 / 110 / 118 (NORAD 41179 - 41183), Space-Track OMM JSON for 2025-01-01 to 2026-01-01, files in `data/ORBCOMM_json/`. The inputs are TLE-based OMM records (TEME, UTC, SGP4), **not** independent position/velocity measurements, so this follows the Starlink methodology (`docs/STARLINK_PIPELINE.md`), not the ISS/OEM one-step methodology.

No script was modified. The existing scripts accept `--catalog-root` / `--results-root`, so ORBCOMM output goes to `data/orbcomm/processed/` and `results/orbcomm/`.

## Commands (from the repository root)

```bash
python -m pip install -r requirements-project.txt
export PYTHONPATH=src            # PowerShell: $env:PYTHONPATH="src"

# 1. Prepare + validate each catalog (repeat for 41180 ... 41183)
python scripts/starlink_prepare.py \
  --input data/ORBCOMM_json/41179_2025-01-01_2026-01-01.json \
  --norad 41179 --output data/orbcomm/processed/41179

# 2. Exact-horizon SGP4 baseline
python scripts/starlink_phase1_corrected.py \
  --norads 41179 41180 41181 41182 41183 \
  --catalog-root data/orbcomm/processed --results-root results/orbcomm \
  --horizons-hours 6 12 24 48 72 168 --reference-tolerance-hours 3

# 3. Direct and physics-residual ELM (validation-selected ridge / alpha)
python scripts/starlink_phase2_elm_v2.py \
  --norads 41179 41180 41181 41182 41183 \
  --catalog-root data/orbcomm/processed --results-root results/orbcomm \
  --hidden 64 --solver qr
```

The 1 h horizon from the Starlink runs was dropped: ORBCOMM element sets arrive about every 10 h (median gap 9.9 h), so a 1 h forecast has almost no matching reference.

## Data quality (step 1)

| NORAD | records | unique epochs | duplicate epochs | median gap (h) | max gap (h) | gaps > 24 h |
|---|---:|---:|---:|---:|---:|---:|
| 41179 | 870 | 753 | 117 | 9.9 | 77.3 | 49 |
| 41180 | 853 | 749 | 104 | 9.9 | 64.1 | 43 |
| 41181 | 840 | 737 | 103 | 10.0 | 64.7 | 36 |
| 41182 | 873 | 752 | 121 | 9.9 | 74.0 | 51 |
| 41183 | 881 | 764 | 117 | 9.9 | 123.3 | 38 |

All records passed the TEME/UTC/SGP4, NORAD, and embedded-TLE checks (0 invalid).

## SGP4 baseline (step 2): position RMSE in km, all eligible forecasts

| NORAD | 6 h | 12 h | 24 h | 48 h | 72 h | 168 h |
|---|---:|---:|---:|---:|---:|---:|
| 41179 | 0.65 | 0.69 | 1.04 | 2.08 | 3.12 | 11.23 |
| 41180 | 0.31 | 0.80 | 1.06 | 2.17 | 3.61 | 14.23 |
| 41181 | 0.51 | 0.50 | 0.70 | 1.19 | 1.48 | 6.62 |
| 41182 | 12.11 | 5.88 | 7.99 | 24.71 | 30.72 | 88.65 |
| 41183 | 2.40 | 14.61 | 3.45 | 14.62 | 29.32 | 142.31 |

41182 and 41183 have much larger RMSE than the other three, but **not** because SGP4 is generally worse for them. Their 24 h median error is 0.45 km and 0.40 km (41179: 0.35 km, 41181: 0.24 km). The RMSE is inflated by a few maneuver events: their largest 24 h errors are 114.5 km and 51.1 km, and their catalogs contain 8 and 7 large mean-motion steps (up to 1.9e-3 and 4.6e-3 rev/day, versus at most 3.5e-4 for the other three). RMSE is dominated by these outliers; medians or maneuver-screened windows would be more representative.

## ELM results (step 3): change of residual-ELM position RMSE vs SGP4, %, test split only (negative = better)

| NORAD | 6 h | 12 h | 24 h | 48 h | 72 h | 168 h |
|---|---:|---:|---:|---:|---:|---:|
| 41179 | -0.6 | -0.4 | +0.3 | -0.7 | +0.2 | -1.0 |
| 41180 | -7.0 | -0.8 | -4.3 | -4.2 | -1.6 | 0.0 |
| 41181 | +1.8 | -7.4 | -18.4 | -11.5 | -8.7 | -5.0 |
| 41182 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 41183 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Test periods start 3-23 Oct 2025 depending on satellite (chronological 55/20/25 split by forecast origin). Mean change over all 30 satellite/horizon cases: -2.3 %. 10 of 30 improved by at least 1 %, 19 of 30 are within 1 % of SGP4, 1 is worse.

The direct ELM (target position from the origin state alone) is far worse than SGP4 everywhere (tens to hundreds of km). It has to reproduce orbital phase from a fixed random tanh layer, which the residual formulation avoids.

## Interpretation and caveats

- SGP4 is already accurate for these satellites (about 1 km at 24 h for 41179-41181), so there is little left to learn. Starlink 44714 was around 100 km at 24 h.
- For 41182/41183 the validation step chose alpha = 0, so the 0.0 % entries are exactly SGP4 (the correction is scaled by alpha = 0), not missing values. The validation windows contain the maneuver-driven errors above, which a smooth correction learned from the origin state cannot predict. Forcing alpha > 0 (`results/orbcomm_forced/`, alphas 0.25/0.5/1) gives mixed, mostly slightly worse test RMSE, e.g. 41183: 6 h 0.36 -> 0.40 km, 12 h 0.50 -> 0.82, 168 h 7.74 -> 9.57; 41182: 24 h 5.31 -> 5.23, 168 h 46.70 -> 44.24. So the fallback was the right choice on this data.
- The only consistent gain is 41181 (about 5-18 %). At 24 h the residual ELM beats SGP4 on 59 of 83 individual forecasts for 41181, but also on 52 of 84 for 41179 where the RMSE is unchanged, so per-forecast win counts alone are weak evidence.
- References are retrospective later-TLE SGP4 estimates, not measurements. One seed, 64 neurons, no confidence intervals.
- Each satellite/horizon has only about 80 test forecasts with overlapping origins.

## Reproduce

`bash scripts/run_orbcomm_pipeline.sh` runs steps 1-3 for all five satellites.
