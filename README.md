# The Physical Crash Frontier: What Finite Option Quotes Can and Cannot Reveal

Paper: Jirong Zhuang, *The Physical Crash Frontier: What Finite Option Quotes Can and Cannot Reveal*, arXiv:2608.23274 (q-fin.CP), 2026.

This repository implements the paper's exact second-order cone representation of the joint identified set of physical crash
probability and unconditional shortfall under a power-utility kernel (Theorem 3.2, gamma = 2), the frontier-tracing
Algorithm 1, the vanishing-lower-bound construction without right-tail control (Proposition 3.3), and the empirical SPX
weekly option analyses of Sections 4.1-4.3 (Tables 1-2, Figures 1-4).

## Layout

- `src/` – library: `config.py` (all parameters), `crash_program.py` (cone program F(I), support, depth and scenario programs),
  `frontier.py` (Algorithm 1, polygons), `quotes.py` (filters, normalization, nested quote sets), `regularity.py`
  (Assumption 3.1 linear program), `panel.py` (shared cross-section pipeline), `bootstrap.py`, `reporting.py`, others.
- `data/data_loader.py` – SPX option cross sections (Massive REST; SPY close via the QuantX Dataloader); `data/generate_synthetic.py` – synthetic cross sections of Experiments 1-2.
- `exp/exp1.py ... exp9.py` – one script per experiment; `tests/` – pytest suite; `results/` – aggregate tables, figures and `RESULTS.md`.

## Usage

```
pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY (exported in the environment)
python -m pytest -m "not market_data"     # unit tests (synthetic inputs)
python -m pytest                           # adds market-data tests (need both keys)
python -m exp.exp1                         # ... through python -m exp.exp9
bash reproduce.sh                          # tests + all experiments
```

| Experiment | Command | Content |
|---|---|---|
| 1 | `python -m exp.exp1` | Cone program, Algorithm 1 and validation on a synthetic cross section |
| 2 | `python -m exp.exp2` | Proposition 3.3 sequence, Jensen check for gamma <= 1, unbounded relaxation |
| 3 | `python -m exp.exp3` | SPX cross sections and regularity LP |
| 4 | `python -m exp.exp4` | Table 1 with circular block bootstrap |
| 5 | `python -m exp.exp5` | Figures 1-2 frontiers and scenario tests (about 15 minutes) |
| 6 | `python -m exp.exp6` | Figure 3 support gaps and layer attribution |
| 7 | `python -m exp.exp7` | Table 2 (gamma = 1 vs 2, K = 0.85) |
| 8 | `python -m exp.exp8` | Figure 4 support-cap sensitivity and unbounded relaxation |
| 9 | `python -m exp.exp9` | Substitution between nearby puts, far wing and calls |

## Data and sample

The paper uses OptionMetrics end-of-day SPX quotes for January 2013 - August 2023 (537 weeks). OptionMetrics is not available
here; the quotes are rebuilt from Massive REST (contract reference data, daily option volume, last NBBO quote up to 16:00 New York time), with the discount factor and forward estimated from
put-call parity. Historical option quotes are available from 9 March 2022, so the realized sample is 9 March 2022 - 30 August 2023
(78 weeks, 228 cross sections). See `results/RESULTS.md` for all deviations and the comparison with the paper's numbers.
Downloaded data is cached under `/tmp/crash_frontier_cache` (outside the repository). The first run downloads the quotes and is slow; later runs use the cache.
