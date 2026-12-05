# Undervisited Radar

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

## What it does

`main.ts` reads each snapshot `<id>.in` from the input dir and writes `<id>.out` with
`{"ranked":[...]}`: up to 10 eligible games (visits < 25,000) that it expects to reach
100,000 total visits within 30 days, the likeliest first.

1. **Per-game features** (`tools/features.ts`). Active days are the days since release, capped at 14.
   The features are: log last day, log mean of the last 3 and last 7 days, OLS slopes of
   log daily visits over the last 7 and 14 days, a spike ratio, log age, flags for age ≤ 14
   and age ≤ 2, the favorite rate and its log, session length and its log, log visits, the
   R² of the 7-day fit, an acceleration ratio, the week drift (median log change from the
   first week to the last over established games), and slope7 minus that drift.
2. **Model** (`tools/gbm.ts`). Gradient boosted regression trees with squared loss that
   predict `y = ln(1 + future30)`. Settings: 200 trees, learning rate 0.1, up to 12 leaves
   per tree (best-first growth), at least 30 samples per leaf, 64 quantile bins.
   Games are ranked by the margin `pred − ln(1 + 100000 − visits)`.
3. **Week type** sets how many ids are output. E is the median 14-day log slope of
   established games, Y is the 90th percentile slope of games aged 15–60 days, and M is
   the top margin. If at least 2 of `E < −0.016`, `Y < 0.075`, `M < −0.44` hold, the week
   is a **none** week and the output is `[]`. Otherwise `E > 0.015` means **viral** (top 10),
   `E < −0.001` means **quiet** (top 2), and anything else is **normal** (top 5).
   A signal backed by too few games (as in the short 2-game example) casts no vote.

Any error writes `{"ranked":[]}`. The output is deterministic and a run takes about 0.1 s.

## How to run

```sh
node main.ts                                   # /input -> /output
MAKEFUN_INPUT_DIR=in MAKEFUN_OUTPUT_DIR=out node main.ts
node tools/train.ts       # refit model.json on the 12 practice snapshots
node tools/eval.ts        # leave-one-snapshot-out CV ('{"sweep":true}' sweeps K)
node tools/devcheck.ts    # run main.ts + the kit checker on all 13 examples
node tools/honest.ts      # honest nested CV of week-type rules (cutoffs refit per fold)
```

The tools read the kit from `/workspace/radar/kit/examples`; set `KIT_DIR` to use another location.
Requires Node 22.18+ and has no dependencies.

## How it was trained

The trees are fitted on every game of the 12 practice snapshots (3,608 rows), including games
at or above 25,000 visits. The label is each game's visits over the next 30 days, taken from
the kit's `outcomes`.
The tree count and leaf count were picked by leave-one-snapshot-out CV over
{60,100,150,200} × {6,8,12,15}. 200 × 12 had the best estimate and close to the lowest RMSE.
K per week type was swept, and 2/5/10 stayed best.

| week | kind | breakouts | CV score | bars 0.2/0.4/0.6 |
|---|---|---|---|---|
| p01 | quiet | 2 | 0.613 | PPP |
| p02 | quiet | 2 | 0.613 | PPP |
| p03 | quiet | 3 | 0.765 | PPP |
| p04 | normal | 5 | 0.485 | PP. |
| p05 | normal | 4 | 0.699 | PPP |
| p06 | normal | 7 | 0.412 | PP. |
| p07 | viral | 15 | 0.707 | PPP |
| p08 | viral | 14 | 0.757 | PPP |
| p09 | viral | 16 | 0.684 | PPP |
| p10–p12 | none | 0 | 1.000 | pass |

CV RMSE is 0.552 and all 12 week types are classified correctly. Bar passes are 25/27 and
none weeks pass 3/3. The estimated hidden score is **93.3 / 100**. With the full model,
the kit checker passes all 13 public examples.

### Honest CV of the week-type rule

The 93.3 above uses week cutoffs that were chosen after looking at all 12 weeks. `tools/honest.ts`
refits every cutoff, centroid or K inside each held-out fold, using the 11 training weeks only. Their
model-based signals (top margin M, expected breakout count S) come from nested predictions
(`tools/cvcache.ts`: one model per pair of held-out weeks, 132 fits).

| rule (refit per fold) | honest est | bars | none |
|---|---|---|---|
| fixed constants (as shipped, not refit) | 93.33 | 25/27 | 3/3 |
| **current rule, midpoint cutoffs refit** | **90.00** | 24/27 | 3/3 |
| nearest centroid on E,Y,M (also +S / +P, E,Y, E) | 90.00 | 24/27 | 3/3 |
| current rule, K = expected count S clamped to type range | 90.00 | 24/27 | 3/3 |
| soft posterior + expected points over {[],2,5,10} | 86.67 | 23/27 | 3/3 |
| soft posterior + expected points over any K | 83.33 | 22/27 | 3/3 |
| current rule with K per type refit in fold | 83.33 | 22/27 | 3/3 |

None weeks are detected 3/3 by every variant, so the confidence margin before `[]` costs nothing
here. The only honest-CV loss is p02 (quiet, E = −0.0021, 0.0023 from the nearest normal week),
which is called normal when held out. p04 and p06 cannot reach the 0.6 bar at any K, so 93.3 is the
ceiling and p02 is the only week any rule could gain. No rule fitted on the training folds gains it,
so the simplest rule (the current one) stays. The expected-points break-even for `[]` is
P(none) ≈ 6b / (5 + 6b) ≈ 0.5 with b ≈ 0.8, so a max-posterior rule like the current one
is already about payoff-optimal.

## License

MIT, see `LICENSE`.
