#!/usr/bin/env bash
# Run the (unchanged) Starlink scripts on the five ORBCOMM satellites.
# Usage, from the repository root:  bash scripts/run_orbcomm_pipeline.sh
set -euo pipefail
export PYTHONPATH=src
SATS="41179 41180 41181 41182 41183"
for n in $SATS; do
  python scripts/starlink_prepare.py \
    --input data/ORBCOMM_json/${n}_2025-01-01_2026-01-01.json \
    --norad "$n" --output data/orbcomm/processed/"$n"
done
python scripts/starlink_phase1_corrected.py --norads $SATS \
  --catalog-root data/orbcomm/processed --results-root results/orbcomm \
  --horizons-hours 6 12 24 48 72 168 --reference-tolerance-hours 3
python scripts/starlink_phase2_elm_v2.py --norads $SATS \
  --catalog-root data/orbcomm/processed --results-root results/orbcomm \
  --hidden 64 --solver qr
