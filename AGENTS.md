# Guide for contributors and coding agents

Implements Zhuang, "The Physical Crash Frontier: What Finite Option Quotes Can and Cannot Reveal" (arXiv:2608.23274):
exact second-order cone program for the physical crash frontier at gamma = 2 (Theorem 3.2), Algorithm 1, Proposition 3.3,
and the SPX empirical analyses (Tables 1-2, Figures 1-4).

## Layout
- `src/` flat library modules; `src/config.py` holds every parameter as a module-level variable with a source comment.
- `data/data_loader.py` is the only market-data entry (Massive REST for option data; QuantX Dataloader for the SPY close); `data/generate_synthetic.py` the only synthetic generator (Experiments 1-2).
- `exp/exp1.py` ... `exp9.py` experiments, run from the repository root as `python -m exp.<name>`.
- `tests/` pytest tests; tests marked `market_data` need API keys and are skipped without them.
- `results/` aggregate tables (`.csv`), static figures (`.png`) and `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`; keys go in an uncommitted `.env` (see `.env.example`) or the environment.
- Tests: `python -m pytest -m "not market_data"` (default quick run); `python -m pytest` includes market-data tests.
- Experiments: `bash reproduce.sh` or `python -m exp.expN`. All experiments run the paper configuration (gamma = 2, K = 0.90, B = 5, grids 32-128, 2,000 bootstrap replications); the sample is limited by data availability, not by a reduced setting.
- After a rerun the experiment commands overwrite the files in `results/`; the numbers and verdicts in `results/RESULTS.md` must be checked against the new files and updated by hand.

## Conventions
- Parameters only in `src/config.py`; data only through `data/`; no raw or date-indexed market series in the repository (caches live under `/tmp`); API keys never in files.
- Experiments call the `src/` signatures as written (see the module docstrings of `src/panel.py`, `src/crash_program.py`, `src/frontier.py`).
