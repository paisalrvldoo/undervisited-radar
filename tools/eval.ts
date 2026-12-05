// Leave-one-snapshot-out CV with the official score and the hidden-points estimate.
// Usage: node tools/eval.ts ['{"nTrees":100,"maxLeaves":8,"policy":{...},"sweep":true}']
import { loadAll, score } from "./data.ts";
import type { Week } from "./data.ts";
import { train, predict, DEFAULT_PARAMS } from "./gbm.ts";
import { weekSignals, classifyWeek, rankIds, DEFAULT_POLICY } from "./features.ts";
import type { Policy } from "./features.ts";

const opt = process.argv[2] ? JSON.parse(process.argv[2]) : {};
const params = { ...DEFAULT_PARAMS, ...(opt.params || {}) };
for (const k of ["nTrees", "maxLeaves", "minLeaf", "lr", "bins"]) if (opt[k] !== undefined) (params as any)[k] = opt[k];
const policy: Policy = { ...DEFAULT_POLICY, ...(opt.policy || {}) };

const weeks = loadAll();
type Held = { w: Week; preds: number[]; E: number; Y: number; rmse: number };
const held: Held[] = [];
let se = 0, cnt = 0;
for (const w of weeks) {
  const tr = weeks.filter((o) => o !== w);
  const m = train(tr.flatMap((o) => o.X), tr.flatMap((o) => o.y), params);
  const preds = w.X.map((x) => predict(m, x));
  let s = 0;
  preds.forEach((p, i) => { s += (p - w.y[i]) ** 2; });
  se += s; cnt += preds.length;
  const { E, Y } = weekSignals(w.games);
  held.push({ w, preds, E, Y, rmse: Math.sqrt(s / preds.length) });
}

function evaluate(pol: Policy, verbose: boolean) {
  let barPass = 0, nb = 0, nonePass = 0, nn = 0, dev = 0;
  const rows: string[] = [];
  for (const h of held) {
    const M = rankIds(h.w.games, h.preds, 1).top;
    const c = classifyWeek(h.E, h.Y, M, pol);
    const { ids } = rankIds(h.w.games, h.preds, c.k);
    const sc = score(ids, h.w.breakouts);
    const bars = [0.2, 0.4, 0.6].map((b) => sc >= b - 1e-12);
    if (sc >= 0.4 - 1e-12) dev++;
    if (h.w.breakouts.length) { nb++; barPass += bars.filter(Boolean).length; }
    else { nn++; if (sc === 1) nonePass++; }
    rows.push(`${h.w.id}  ${h.w.kind.padEnd(12)} ${String(h.w.breakouts.length).padStart(2)}  E=${h.E.toFixed(4).padStart(7)} Y=${h.Y.toFixed(3)} M=${M.toFixed(2).padStart(6)}  -> ${c.type.padEnd(6)} k=${String(c.k).padStart(2)}  score=${sc.toFixed(3)}  bars=${bars.map((b) => (b ? "P" : ".")).join("")}  rmse=${h.rmse.toFixed(3)}`);
  }
  const est = 90 * barPass / (3 * Math.max(1, nb)) + 10 * (nn ? nonePass / nn : 0);
  if (verbose) {
    console.log(rows.join("\n"));
    console.log(`bar passes ${barPass}/${3 * nb}, none passes ${nonePass}/${nn}, dev passes (0.4) ${dev}/12`);
  }
  return { est, barPass, nonePass, dev };
}

console.log(`params ${JSON.stringify(params)}  CV rmse ${Math.sqrt(se / cnt).toFixed(4)}`);
const r = evaluate(policy, true);
console.log(`EST_HIDDEN ${r.est.toFixed(2)}`);
if (opt.sweep) {
  for (const kq of [1, 2, 3, 4]) for (const kn of [3, 4, 5, 6, 8]) for (const kv of [8, 10]) {
    const e = evaluate({ ...policy, kQuiet: kq, kNormal: kn, kViral: kv }, false);
    console.log(`kQuiet=${kq} kNormal=${kn} kViral=${kv}  est=${e.est.toFixed(2)} bars=${e.barPass} dev=${e.dev}`);
  }
}
