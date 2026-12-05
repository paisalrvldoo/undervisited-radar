// Trains the 3-GBM ensemble on all 12 practice snapshots + fits the Bayes policy on out-of-sample
// LOWO CV predictions, and writes one-line model.json.
// Usage: node tools/train.ts
import { writeFileSync } from "node:fs";
import { loadAll } from "./data.ts";
import { trainEnsemble, predict, ENSEMBLE_SPECS } from "./gbm.ts";
import { DEFAULT_POLICY, FEATURE_NAMES, weekSignals, margin, rankIds } from "./features.ts";
import { fitBayesPolicy } from "./policy.ts";
import type { Kind } from "./policy.ts";

const kindOf = (nb: number): Kind => (nb === 0 ? "none" : nb <= 3 ? "quiet" : nb <= 8 ? "normal" : "viral");

const t0 = Date.now();
const weeks = loadAll();
// Out-of-sample 12-fold predictions so Bayes policy stats (M, sigma) are uninflated.
const rows: { kind: Kind; E: number; Y: number; M: number }[] = [];
let se = 0, cnt = 0;
for (let f = 0; f < weeks.length; f++) {
  const tr = weeks.filter((_, i) => i !== f);
  const mf = trainEnsemble(tr.flatMap((o) => o.X), tr.flatMap((o) => o.y), ENSEMBLE_SPECS);
  const ps = weeks[f].X.map((x) => predict(mf, x));
  weeks[f].games.forEach((g, i) => {
    if (g.visits < 25000 && Math.abs(margin(ps[i], g.visits)) <= 2) { se += (weeks[f].y[i] - ps[i]) ** 2; cnt++; }
  });
  const { E, Y } = weekSignals(weeks[f].games);
  rows.push({ kind: kindOf(weeks[f].breakouts.length), E, Y, M: rankIds(weeks[f].games, ps, 1).top });
}
const sigma = cnt ? Math.sqrt(se / cnt) : 0.72;
const bayes = fitBayesPolicy(rows, sigma, 2, 0.35);

const X = weeks.flatMap((w) => w.X);
const y = weeks.flatMap((w) => w.y);
const model = trainEnsemble(X, y, ENSEMBLE_SPECS);
const out = { v: 2, features: FEATURE_NAMES.length, policy: DEFAULT_POLICY, bayes, base: model.base, trees: model.trees };
const json = JSON.stringify(out);
writeFileSync(new URL("../model.json", import.meta.url), json + "\n");
console.log(`trained 3-GBM ensemble (${model.trees.length} trees) on ${X.length} rows in ${Date.now() - t0} ms, sigma=${sigma.toFixed(4)}, model.json ${json.length} bytes`);
