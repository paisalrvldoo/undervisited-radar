# Undervisited Radar

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

## What it does

`main.ts` reads each snapshot `<id>.in` from the input dir and writes `<id>.out` with
`{"ranked":[...]}`: up to 10 eligible games (visits < 25,000) that it expects to reach
100,000 total visits within 30 days, the likeliest first.

1. **Per-game features** (`tools/features.ts`, 26 features). Active days are `days_since_release`
   capped at 14. Core features cover log last/3d/7d daily visits, 7d and 14d OLS log slopes,
   peak-to-3d spike ratio, log age, age ≤ 14 and ≤ 2 flags, favorite rate and session length
   (raw and log), log total visits, 7d R², acceleration, and established-game drift. Eight
   additional robustness features capture sustained growth vs. late-window spikes and staying
   power: `max_jump` (max 1-day log jump), `r2_14`, `resid_sd14`, `peak_pos`, `stay`
   (`ln_fav_rate + ln_session`), spike-free `clean_drift`, `slope14 - clean_drift`, and
   `visits_per_day` (`ln((visits+1)/(age*(m7+1)))`).
2. **Model** (`tools/gbm.ts`). A 3-GBM ensemble with squared loss predicting `y = ln(1 + future30)`
   and deterministic per-tree column subsampling (`colSample = 0.75`): 120×8 (48 bins, seed 11),
   130×10 (64 bins, seed 22), and 140×12 (96 bins, seed 33), `lr = 0.08`, flattened into a single
   390-tree `model.json` (~85 KB raw, ~27 KB gzipped, one line). Eligible games are ranked by
   margin `pred − ln(1 + 100000 − visits)`.
3. **Spike-free drift & Bayes-conditioned K policy** (`tools/features.ts`, `tools/policy.ts`).
   Week signal `E` is the 10% trimmed mean of 14-day log slopes across non-spike games
   (`age > 60`, `maxJump < 1.2`), `Y` is the 90th-percentile slope of games aged 15–60, and `M`
   is the top eligible margin. Using class means/SDs and eligible near-boundary residual `sigma`
   fitted strictly on out-of-sample CV predictions (stored in `model.json`'s `bayes` block),
   `decideBayes` computes a tempered diagonal-Gaussian posterior `P(c | E, Y, M)` under the
   hidden-mix prior `{none: 2/17, quiet: 6/17, normal: 3/17, viral: 6/17}` and selects
   `K ∈ {0..10}` maximizing expected hidden points: `5 × P(none)` for `[]` (guarded by requiring
   at least 2 finite week signals so tiny snapshots like `ex1` never trigger `none`), vs.
   `sum_c P(c) × E[passVal(K) | |T| ∈ range(c)]` computed from calibrated per-game probabilities
   `Phi(margin / sigma)` (exact top-10 enumeration convolved with tail Poisson-binomial +
   Poisson(0.35) sleeper rate).

Any error writes `{"ranked":[]}`. Output is deterministic; a single 337-game snapshot runs in
~96 ms (all 13 dev examples in ~207 ms).

## How to run

```sh
node main.ts                                   # /input -> /output
MAKEFUN_INPUT_DIR=in MAKEFUN_OUTPUT_DIR=out node main.ts
node tools/train.ts       # refit 3-GBM ensemble + out-of-sample Bayes policy -> model.json
node tools/devcheck.ts    # run main.ts + kit checker on all 13 public examples
node tools/synth.ts 60    # realism comparison: 12 real CV weeks vs 60 synth weeks/kind
node tools/robust.ts      # 100% honest nested LOWO CV + 510 seeded synthetic weeks
node tools/cvcache.ts     # rebuild tmp_out/cvcache_v2.json (132-fit nested CV cache)
```

Tools read the kit from `/workspace/radar/kit/examples` (override with `KIT_DIR`). Requires
Node 22.18+ with zero dependencies.

## Evaluation & robustness (pass 3)

Rules are evaluated on **(a)** 100% honest nested 132-fit LOWO CV on the 12 practice weeks
(every week cutoff, class stat, and `sigma` refit strictly inside each fold), weighted both
equally (`90 × barPass/27 + 10 × nonePass/3`) and by the hidden test mix
(`6 quiet, 3 normal, 6 viral, 2 none`: quiet 2×, viral 2×, normal 1×, none 2/3×), and **(b)**
510 seeded synthetic weeks (`mult = 30`, drawn in exact hidden-mix proportions by
`tools/synth.ts` calibrated to the 12 practice weeks).

### Real-vs-synthetic calibration (`node tools/synth.ts 60`)

| kind | real bk / E / Y / M1 / rmse | synth (60/kind) bk / E / Y / M1 / rmse |
|---|---|---|
| quiet | 2.0 / −0.0100 / 0.099 / −0.17 / 0.455 | 2.0 / −0.0109 / 0.107 / −0.11 / 0.450 |
| normal | 5.0 / −0.0002 / 0.150 / +0.17 / 0.536 | 5.0 / −0.0012 / 0.153 / +0.19 / 0.504 |
| viral | 15.0 / +0.0250 / 0.205 / +0.73 / 0.691 | 13.0 / +0.0246 / 0.218 / +0.75 / 0.610 |
| none | 0.0 / −0.0252 / 0.051 / −0.72 / 0.401 | 0.0 / −0.0263 / 0.054 / −0.76 / 0.404 |

### Model & policy comparison

| rule / version | honest CV eq | honest CV mix | synth (510, seed 20261205) | synth (510, seed 99999) | dev checker |
|---|---|---|---|---|---|
| v1 base 200×12 + fixed cuts (leaked) | 93.33 | 96.00 | 75.40 ± 1.31 | 76.47 ± 1.32 | 13/13 |
| v1 base 200×12 + mid (2/5/10, refit) | 90.00 | 92.00 | 75.57 ± 1.30 | 76.27 ± 1.32 | 13/13 |
| v1 base 200×12 + evNone (t=2) | 90.00 | 92.00 | 75.77 ± 1.30 | — | 13/13 |
| v1 base 200×12 + probScore+mid | 93.33 | 96.00 | 77.17 ± 1.18 | — | 13/13 |
| v1 base 200×12 + condPass (old E, sd45) | 93.33 | 96.00 | 77.90 ± 1.14 | 79.07 ± 1.09 | 13/13 |
| v2 compact 1× (200×12) + cleanE + condPass | 96.67 | 98.00 | 83.60 ± 1.05 | — | 13/13 |
| v2 3-GBM ensemble + cleanE + mid (2/5/10) | 90.00 | 92.00 | 85.70 ± 1.16 | 84.83 ± 1.18 | 13/13 |
| v2 3-GBM ensemble + cleanE + evNone | 90.00 | 92.00 | 85.70 ± 1.16 | 85.00 ± 1.17 | 13/13 |
| v2 3-GBM ensemble + cleanE + probBars+ev | 93.33 | 96.00 | 86.73 ± 0.99 | 85.93 ± 1.01 | 13/13 |
| **v2 3-GBM ensemble + cleanE + condPass (shipped)** | **96.67** | **98.00** | **87.23 ± 0.95** | **86.53 ± 0.99** | **13/13** |

Per-week honest nested CV for the shipped v2 entry (26/27 bars, 3/3 none, CV RMSE 0.5303):
`p01: k=2 (0.613 PPP)`, `p02: k=2 (0.613 PPP)`, `p03: k=3 (0.704 PPP)`, `p04: k=6 (0.621 PPP)`,
`p05: k=4 (0.640 PPP)`, `p06: k=6 (0.520 PP.)`, `p07: k=10 (0.643 PPP)`, `p08: k=10 (0.870 PPP)`,
`p09: k=10 (0.831 PPP)`, `p10–p12: k=0 (1.000 pass)`.

## License

MIT, see `LICENSE`.
