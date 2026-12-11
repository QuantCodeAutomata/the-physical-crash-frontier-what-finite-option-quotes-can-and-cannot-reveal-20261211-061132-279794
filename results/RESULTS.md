# Results: The Physical Crash Frontier: What Finite Option Quotes Can and Cannot Reveal

Paper: Jirong Zhuang, *The Physical Crash Frontier: What Finite Option Quotes Can and Cannot Reveal*, arXiv:2608.23274 (2026).

All numbers below come from the files saved in `results/` by the final run of `python -m exp.exp1` ... `exp9`.
Configuration: gamma = 2, K = 0.90, B = 5 (paper defaults), Clarabel conic solver, 2,000 bootstrap replications, direction grids 32-128.
Verdict rule (thresholds applied to the medians shown): *reproduced* = within the paper's range or within 10% of the paper's value with the same sign; *not reproduced* = opposite sign or more than 50% away; otherwise *partially reproduced*.
The realized option sample (9 Mar 2022 - 30 Aug 2023, 228 cross sections) is a small slice of the paper's sample (Jan 2013 - Aug 2023, 1,115 cross sections); verdicts are assigned mechanically regardless.

## Experiment 1: Exact second-order cone representation and frontier tracing (Theorem 3.2, Algorithm 1) — `exp1_*.csv`, `exp1_frontier.png`
Synthetic cross section (discretized lognormal Q*, sigma 0.25, 41 strikes, +-5% quote bands, D = 0.995, F = 4000).
Marginal bounds: q in [0.0347, 0.3886], l in [0.00806, 0.0333], depth s in [0.0212, 0.3639] (conditional average decline in [12.12%, 46.39%]).
Checks in `exp1_validation.csv` (all pass): coordinate bounds satisfy 0 <= q <= 1 and 0 <= l <= K q; the base measure's (q, l) lies in the rectangle and is feasible with both targets fixed; the cone supports are never below the supports of a brute-force grid LP over measures (min difference 9e-7, within solver accuracy) and exceed them by at most 1.8e-5; P_in lies inside P_out and a dense 7,200-direction sweep satisfies P_in <= H <= P_out; depth endpoints lie in [0, K]; 16 interior points of P_in are feasible; the rectangle corner (0.97 q^+, l^+) is infeasible (joint maximum of l at q = 0.3770 is 0.02425 < marginal l^+ = 0.03329) although each coordinate satisfies its marginal bound.
Geometric gap (`exp1_gap_vs_grid.csv`): 15.5% (8 directions), 4.9% (16), 2.8% (32), 1.7% (64), 0.51% (128), decreasing under doubling and below the 1% tolerance. Paper: 32-128 directions achieve at most 0.99% — verdict: reproduced (qualitative properties and gap below 1%).

## Experiment 2: Vanishing lower bounds without right-tail control (Proposition 3.3) — `exp2_*.csv`, `exp2_sequence.png`
For gamma in {1.5, 2, 3} the sequence Q_H is admissible for large H (valid for 4, 6 and 7 of the 7 values of H in 10^2...10^8 respectively; small H violate quote bands or nonnegativity, as the proposition only requires large H). At H = 10^8: M_gamma = 101.05 (gamma 1.5), 10,001.2 (gamma 2), 1.0e8 (gamma 3), matching the predicted divergence H^((gamma-1)/2) (e.g. 10,001.2 vs 10,001.2 at gamma = 2); q = 0.0020, 1.6e-5, 1.1e-9 and l = 4.4e-4, 3.2e-6, 1.9e-10, tending to zero. Verdict: reproduced.
For gamma = 0.5 and 1, M_gamma <= 1 (max 0.978 and 1.000) and the conditional depth stays at 0.262 and 0.238 (not forced to zero). Verdict: reproduced.
Relaxed unbounded program (gamma = 2): probability lower endpoint 0 (B = 5: 0), depth interval nested B=5 ⊂ relaxed ⊂ [0, K], relaxed/B=5 depth width ratio 0.999996. Verdict: reproduced (paper: ratio at most 1.0002 on SPX; here a synthetic illustration).

## Experiment 3: SPX cross-section construction and interior regularity — `exp3_summary.csv`, `exp3_margins_by_quote_set.csv`
| Quantity | Paper | Here | Verdict |
|---|---|---|---|
| Cross sections | 1,115 over 537 weeks | 228 over 78 weeks (76 per horizon) | not reproduced (sample) |
| Regularity witnesses (all OTM) | 1,112 of 1,115 (99.7%) | 226 of 228 (99.1%) | reproduced |
| Full-OTM accepted | 1,098 (402/372/324) | 225 (73/76/76) | not reproduced (sample) |
| Matched under four quote sets | 976 | 180 (57/54/69) | not reproduced (sample) |
| Median OTM quotes | 105 / 144 / 95.5 | 165 / 177.5 / 134 | not reproduced (+57%) / partially (+23%) / partially (+40%) |

Acceptance here means the conic programs of all coordinate directions solve (`optimal` or `optimal_inaccurate`) with q^+ >= q^-; the paper does not define its acceptance checks. The regularity LP maximizes the common margin on a 1,500-point grid; the smallest all-OTM margin is slightly negative in 2 sections (min -6.7e-5).

## Experiment 4: Bounds under nested quote sets and bootstrap (Table 1) — `exp4_panel_a/b/c.csv`
Panel A (medians, 23 / 30 / 37 days, all OTM):
| Metric | Paper | Here | Verdict |
|---|---|---|---|
| q [lo, hi] % | [0.71, 2.11] / [1.42, 3.29] / [1.97, 4.53] | [1.76, 3.56] / [2.77, 5.42] / [3.60, 6.81] | not reproduced |
| l [lo, hi] % | [0.047, 0.061] / [0.086, 0.105] / [0.127, 0.152] | [0.086, 0.097] / [0.149, 0.160] / [0.209, 0.238] | not reproduced |
| s [lo, hi] pp | [2.44, 7.35] / [2.81, 7.00] / [2.94, 7.44] | [2.64, 5.57] / [3.01, 5.86] / [3.28, 6.47] | lower endpoints reproduced (23, 30 days) / partially (37); upper partially reproduced |
| Average decline % | 12.4 - 17.4 | 12.6 - 16.5 | reproduced (lower end), partially (upper end) |

Panel B (median probability widths in pp; pair / local eight / wing / all OTM; sample = 57/54/69 matched sections):
| Horizon | Paper | Here | Verdict |
|---|---|---|---|
| 23 | 7.05 / 1.86 / 1.39 / 1.34 | 10.71 / 3.48 / 2.21 / 2.16 | not reproduced |
| 30 | 12.14 / 2.87 / 1.91 / 1.82 | 15.16 / 3.62 / 2.53 / 2.24 | partially reproduced |
| 37 | 13.80 / 3.42 / 2.50 / 2.36 | 19.72 / 4.98 / 3.26 / 2.94 | partially reproduced |
| Total reduction pair -> all OTM, % [95% CI] | 79.9 [78.3, 81.3] / 84.4 [83.0, 86.1] / 81.8 [80.5, 83.2] | 79.5 [74.9, 82.2] / 83.6 [80.8, 86.3] / 83.3 [79.6, 85.3] | reproduced (all three, central values within 2%) |

Panel C (reductions relative to the preceding set, %):
| Layer | Paper | Here | Verdict |
|---|---|---|---|
| pair -> local eight | 68.9 / 72.5 / 72.5 | 65.2 / 69.3 / 66.5 | reproduced |
| local eight -> wing | 28.0 / 35.2 / 27.1 | 30.5 / 35.1 / 32.5 | reproduced (23, 30 days), partially (37 days) |
| wing -> all OTM | 2.6 / 4.2 / 5.0 | 6.1 / 8.3 / 9.9 | not reproduced |

The qualitative finding (about 80% total width reduction, nearby puts supplying most of it, calls adding little) holds. The remaining gap in levels (wider probability intervals, more quotes per section) was not isolated to a cause; the sample period and the quote source differ from the paper's.

## Experiment 5: Frontiers across market states and scenario tests (Figures 1-2) — `exp5_gaps.csv`, `exp5_scenarios.csv`, `exp5_fig1_market_states.png`, `exp5_fig2_horizons.png`
Frontiers are traced for four nested quote sets on 30-day cross sections of 27 Apr 2022, 8 Jun 2022 and 19 Jul 2023 (Figure 1 analogue) and on 8 Jun 2022 at the 23-, 30- and 37-day horizons (Figure 2 analogue). The maximum geometric gap is 0.995% of the put-pair scale (24 traced frontiers, all converged, 32-128 directions); paper: 0.99%, tolerance 1% — verdict: reproduced.
Scenario tests on 8 Jun 2022, 30 days (all OTM; q_0 at 50/80/95% of the marginal probability interval: 5.93%, 6.77%, 7.20%): marginal-implied conditional decline 13.86 / 13.38 / 13.18% vs joint-allowed 13.86 / 13.35 / 13.10%; the corner (q_0, marginal l^+) is infeasible in all three cases although each coordinate satisfies its marginal bound, and interior points are feasible. Verdict: the paper's qualitative result (joint bound below the marginal combination, marginal corner unsupported) is reproduced; the paper's specific values (18.53%, 19.05% vs 18.63%) are not reproduced because 25 March 2020 is outside the available sample.

## Experiment 6: Information beyond marginal intervals (Figure 3) — `exp6_panel_a.csv`, `exp6_panel_b.csv`, `exp6_fig3_support_gaps.png`
Panel A (median normalized gap, % of put-pair scale; 23 / 30 / 37 days; 180 matched sections):
| Direction | Paper | Here | Verdict |
|---|---|---|---|
| high q, high l | 4.00 / 3.00 / 3.20 | 2.84 / 2.13 / 2.09 | partially reproduced |
| low q, high l | 3.55 / 2.74 / 2.95 | 2.74 / 2.09 / 2.16 | partially reproduced |
| high q, low l | 0.07 / 0.06 / 0.07 | -0.043 / -0.024 / -0.018 | not reproduced (sign: small negative medians, impossible in exact arithmetic) |
| low q, low l | 0.15 / 0.12 / 0.15 | -0.052 / -0.039 / -0.035 | not reproduced (sign; same) |

Conversions with positive shortfall weight: probability adjustments 0.37 / 0.48 / 0.52 pp (high q, high l) and 0.37 / 0.48 / 0.51 pp (low q, high l), inside the paper's 0.37-0.64 range — reproduced; shortfall adjustments 0.64 / 0.64 / 0.87 and 0.64 / 0.60 / 0.88 bp against 0.43-0.83 — partially reproduced. Negative shortfall weights: absolute medians below 0.014 in both units, below the paper's 0.04 bound — reproduced.
Panel B (median over horizons of normalized contraction, %; paper in parentheses, layers pair->local8 / local8->wing / wing->all): high q/high l 29.0 / 11.7 / 0.03 (33 / 10 / 0): partially / partially / reproduced; high q/low l 45.5 / 47.2 / 2.2 (51 / 42 / 1): partially / partially / not reproduced; low q/high l 1.7 / 9.9 / -0.003 (1 / 8 / 0): partially / partially / reproduced; low q/low l 12.8 / 47.0 / 5.2 (9 / 43 / 3): partially / partially / not reproduced. Nearby puts contribute most for positive probability weight and the remaining wing for negative probability weight: holds.

## Experiment 7: Kernel and threshold sensitivity (Table 2) — `exp7_panel_a.csv`, `exp7_panel_b.csv`
Panel A (K = 0.90, medians of within-section widths; 23 / 30 / 37 days; samples 73/76/76 vs paper 402/364/324):
| Metric | Paper | Here | Verdict |
|---|---|---|---|
| q width gamma=1 (pp) | 1.55 / 2.08 / 2.56 | 2.02 / 2.72 / 3.25 | partially reproduced |
| q width gamma=2 (pp) | 1.40 / 1.89 / 2.32 | 1.82 / 2.44 / 2.92 | partially reproduced |
| l width gamma=1 (%) | 0.017 / 0.024 / 0.032 | 0.0113 / 0.0122 / 0.0156 | partially / partially / not reproduced |
| l width gamma=2 (%) | 0.013 / 0.017 / 0.023 | 0.0098 / 0.0112 / 0.0141 | partially reproduced |
| s width gamma=1 (pp) | 4.94 / 4.25 / 4.55 | 3.07 / 2.87 / 3.01 | partially reproduced |
| s width gamma=2 (pp) | 4.81 / 4.05 / 4.28 | 2.92 / 2.78 / 2.92 | partially reproduced |
| Median q-width reduction gamma 1 -> 2 (%) | 9.3 - 9.5 | 10.0 / 10.2 / 10.2 | reproduced (within 10%) |

Narrower intervals under gamma = 2 than gamma = 1 hold in every row. Panel B (gamma = 2, K = 0.85; probability endpoints in %, widths in pp):
| Metric | Paper | Here | Verdict |
|---|---|---|---|
| q [lo, hi] | [0.14, 0.70] / [0.33, 1.08] / [0.47, 1.61] | [0.30, 0.89] / [0.58, 1.47] / [0.91, 2.24] | lower endpoints not reproduced; upper partially reproduced |
| q width | 0.53 / 0.76 / 1.07 | 0.57 / 1.02 / 1.26 | reproduced / partially / partially |
| depth width | 9.98 / 7.69 / 8.07 | 5.90 / 5.41 / 5.22 | partially reproduced |
Samples here: 74/76/76 (probability) and 74/76/76 (depth) vs the paper's 404/373/330 and 393/361/328. The qualitative finding that a small probability width coexists with a depth width of several points holds.

## Experiment 8: Support-cap sensitivity and unbounded relaxation (Figure 4) — `exp8_ratios.csv`, `exp8_qlo_change.csv`, `exp8_fig4_support_cap.png`
Subsample: 60 sections per horizon (30 sections with the lowest and 30 with the highest all-OTM probability upper bound; the paper does not state its selection rule).
| Metric | Paper | Here | Verdict |
|---|---|---|---|
| Median q^- ratio B=2 / B=10 (% of B=5) | 100 / 100 | 100.011-100.016 / 99.976-99.982 | reproduced |
| Median depth-width ratio B=2 / 10 | 100 / 100 | 99.9999-100.001 / 99.9997-100.000 | reproduced |
| B = infinity: q^- ratio | 0 | 0 (all horizons) | reproduced |
| B = infinity: median depth-width ratio | 100 | 100.012 / 100.006 / 99.9998 | reproduced |
| Maximum relaxed depth-width ratio | at most 1.0002 | 1.0029 / 1.0021 / 1.0020 | partially reproduced |
| Median fall of q^- from B=2 to B=10 (pp) | 0.0008 | 0.00054 / 0.00093 / 0.00138 | reproduced (23, 30 days), partially (37 days) |
| 95th percentile of that fall (pp) | 0.0053 | 0.0029 / 0.0023 / 0.0098 | partially reproduced |
The nesting B=5 ⊂ relaxed ⊂ [0, K] holds in all 60 sections per horizon for the finite caps (`nesting_holds` column).

## Experiment 9: Substitution between nearby puts, the far wing and calls — `exp9_substitution.csv`
Median probability-width changes relative to all OTM (pp; 23 / 30 / 37 days; 60 sections per horizon):
| Ablation | Paper | Here | Verdict |
|---|---|---|---|
| Without six nearby puts | about 0 | 3.4e-5 / 1.7e-5 / 3.8e-5 | reproduced |
| Without puts beyond local eight | 0.46 - 0.76 | 0.60 / 1.01 / 1.26 | reproduced (23 days) / partially (30) / not reproduced (37) |
| Without calls | 0.05 - 0.13 | 0.124 / 0.189 / 0.298 | reproduced (23 days) / partially (30) / not reproduced (37) |
The ordering (far wing carries more incremental probability information than calls; nearby puts are substitutable) holds at every horizon.

## Deviations from the paper
- **Data source.** The paper uses OptionMetrics end-of-day SPX quotes. Here the quotes come from Massive REST: SPX/SPXW contract reference data, daily option volume bars (volume > 0 filter) and the last NBBO bid/ask at or before 16:00 New York time. One root (SPX or SPXW) is kept per expiry, the one with larger volume. The SPY daily close from the QuantX Dataloader (not dividend-adjusted, source reported by the loader) serves only as a coarse index-level proxy to bound the requested strike range; no SPX option series comes from another source.
- **Discount factor and forward.** The paper does not specify their construction; here they come from an OLS put-call-parity fit over the ten strikes with smallest |C - P|.
- **Sample.** Historical option quotes are available from 9 March 2022, so the sample is 9 Mar 2022 - 30 Aug 2023 (78 weeks, 228 cross sections: 76 per horizon) instead of Jan 2013 - Aug 2023 (537 weeks, 1,115 sections); the paper's end date is kept. Weeks without contracts (e.g. 15 Apr 2022, 7 Apr 2023) are skipped. The full sample cannot be run with this data source.
- **Market states.** The paper's 26 Aug 2015, 4 Dec 2019 and 25 Mar 2020 states are outside the sample; Experiment 5 uses 27 Apr 2022, 8 Jun 2022 (also in the paper) and 19 Jul 2023 instead, and the March 2020 horizon comparison is replaced by the three horizons of 8 Jun 2022. The scenario test uses proposed probabilities at fractions of the marginal interval instead of q_0 = 18.53%, which lies outside the bounds available on 8 Jun 2022.
- **Quote sets.** The "six nearest puts" are the six retained puts nearest to K besides the put pair; OTM calls are strikes above the forward, OTM puts at or below it.
- **Acceptance criteria.** The paper does not define numerical acceptance; here it is solver status `optimal`/`optimal_inaccurate` for the marginal programs with q^+ >= q^-. Matched sections are those accepted under all four quote sets. The Panel A depth samples equal the probability samples.
- **Support gaps.** Gaps are computed from solver outputs with a tolerance of 1e-8 to 1e-6; gaps in the nearly-tight directions come out slightly negative (-0.02 to -0.05% of the put-pair scale; Experiment 6, high q/low l and low q/low l), which cannot occur in exact arithmetic. A tighter Clarabel tolerance did not change a test cross section's bounds; the cause of the difference from the paper's positive medians (0.07-0.15%) was not identified.
- **Robustness subsample.** The paper does not state the selection rule of the 180 calm and stressed sections; here, per horizon, the 30 sections with the lowest and the 30 with the highest all-OTM probability upper bound among accepted sections.
- **Regularity LP.** Grid of 1,500 points on [0, B] excluding neighbourhoods (1e-6) of strikes, K and the forward; positive mass of at least 1e-3 on each side of the forward is imposed in the LP.
- **Experiment 1 and 2 data.** Synthetic by the paper's validation design (the paper does not specify its synthetic validation protocol); the reference package of the author could not be installed, so no cross-validation against it was done.
- **Gap to the paper's levels (Tables 1-2, Figure 3).** Probability and shortfall intervals are wider and depth intervals narrower than in the paper, with more quotes per cross section. The sample differs (2022-2023 versus 2013-2023) and so does the quote source; the cause was not identified by a controlled experiment.

## Not reproduced
- The 1,115-section dataset (537 weeks, 2013-2022 portion) and all counts that depend on it (1,098, 976, 1,090, 1,107, 402/372/324): the data source provides option quotes only from March 2022.
- Figure 1 states 26 Aug 2015, 4 Dec 2019 and 25 Mar 2020; Figure 2 dates 11, 25 and 18 March 2020; and the numerical scenario (18.53%, 19.05% vs 18.63%): outside the available sample.
- Table 2 sample counts (404/373/330, 393/361/328) and the 180-section subsample of the paper (its selection rule is not stated).
