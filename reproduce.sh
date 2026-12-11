#!/bin/bash
# Runs the tests and every experiment with the configuration described in README.md.
set -e
python -m pytest -m "not market_data"
for e in exp1 exp2 exp3 exp4 exp5 exp6 exp7 exp8 exp9; do
  python -m exp.$e
done
