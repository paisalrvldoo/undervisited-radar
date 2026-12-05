// Fast 12-fold leave-one-week-out CV on the 12 practice snapshots for the shipped v2 26-feature
// 3-GBM ensemble (ENSEMBLE_SPECS) and Bayes-conditioned policy (tools/policy.ts), plus optional
// legacy v1 single-GBM / fixed-cutoff (classifyWeek) comparisons.
// Superseded by tools/robust.ts (132-fit strictly nested CV + 510-week synthetic suite) for final
// model/policy selection; here per-fold Bayes stats use outer CV preds for quick ~9 s iteration.
// Usage: node tools/eval.ts ['{"single":false,"temp":2,"extraMean":0.35,"policy":{...},"sweep":false}']
import { loadAll, score, kind4 } from "./data.ts";
import type { Week, WeekKind } from "./data.ts";
import { train, trainEnsemble, predict, DEFAULT_PARAMS, ENSEMBLE_SPECS } from "./gbm.ts";
import type { GbmParams } from "./gbm.ts";
import { weekSignals, classifyWeek, rankIds, margin, DEFAULT_POLICY } from "./features.ts";
import type { Policy } from "./features.ts";
import { fitBayesPolicy, decideBayes } from "./policy.ts";

const HIDDEN_MIX: Record<WeekKind, number> = { quiet: 6, normal: 3, viral: 6, none: 2 };
const SINGLE_KEYS = ["params", "nTrees", "maxLeaves", "minLeaf", "lr", "bins", "colSample", "seed"];

const opt = process.argv[2] ? JSON.parse(process.argv[2]) : {};
const useSingle = Boolean(opt.single || SINGLE_KEYS.some((k) => opt[k] !== undefined));
const singleParams: GbmParams = { ...DEFAULT_PARAMS, ...(opt.params || {}) };
for (const k of SINGLE_KEYS.slice(1)) if (opt[k] !== undefined) (singleParams as Record<string, number>)[k] = opt[k];
const specs: GbmParams[] = Array.isArray(opt.specs) ? opt.specs : ENSEMBLE_SPECS;
const legacyPolicy: Policy = { ...DEFAULT_POLICY, ...(opt.policy || {}) };
const temp = opt.temp !== undefined ? Number(opt.temp) : 2;
const extraMean = opt.extraMean !== undefined ? Number(opt.extraMean) : 0.35;

const weeks = loadAll();
type Held = { w: Week; preds: number[]; E: number; Y: number; M: number; rmse: number };
const held: Held[] = [];
let se = 0, cnt = 0;

for (const w of weeks) {
  const tr = weeks.filter((o) => o !== w);
  const trX = tr.flatMap((o) => o.X), trY = tr.flatMap((o) => o.y);
  const m = useSingle ? train(trX, trY, singleParams) : trainEnsemble(trX, trY, specs);
  const preds = w.X.map((x) => predict(m, x));
  let s = 0;
  preds.forEach((p, i) => { s += (p - w.y[i]) ** 2; });
  se += s; cnt += preds.length;
  const { E, Y } = weekSignals(w.games);
  held.push({ w, preds, E, Y, M: rankIds(w.games, preds, 1).top, rmse: Math.sqrt(s / preds.length) });
}

function residSigma(subset: Held[]): number {
  let s = 0, n = 0;
  for (const h of subset) {
    h.w.games.forEach((g, i) => {
      if (g.visits < 25000 && Math.abs(margin(h.preds[i], g.visits)) <= 2) {
        s += (h.w.y[i] - h.preds[i]) ** 2;
        n++;
      }
    });
  }
  return n ? Math.sqrt(s / n) : 0.72;
}

function summarize(decide: (h: Held, idx: number) => { type: string; k: number }, verbose: boolean) {
  let barPass = 0, nb = 0, nonePass = 0, nn = 0, dev = 0;
  const byK: Record<WeekKind, number[]> = { quiet: [], normal: [], viral: [], none: [] };
  const rows: string[] = [];
  held.forEach((h, idx) => {
    const c = decide(h, idx);
    const { ids } = rankIds(h.w.games, h.preds, c.k);
    const sc = score(ids, h.w.breakouts);
    const bars = [0.2, 0.4, 0.6].map((b) => sc >= b - 1e-12);
    const k4 = kind4(h.w.breakouts.length);
    if (sc >= 0.4 - 1e-12) dev++;
    if (k4 === "none") { nn++; if (sc === 1) nonePass++; byK.none.push(sc === 1 ? 5 : 0); }
    else { const bp = bars.filter(Boolean).length; nb++; barPass += bp; byK[k4].push(2 * bp); }
    rows.push(
      `${h.w.id}  ${h.w.kind.padEnd(12)} ${String(h.w.breakouts.length).padStart(2)}  ` +
      `E=${h.E.toFixed(4).padStart(7)} Y=${h.Y.toFixed(3)} M=${h.M.toFixed(2).padStart(6)}  ` +
      `-> ${c.type.padEnd(6)} k=${String(c.k).padStart(2)}  score=${sc.toFixed(3)}  ` +
      `bars=${bars.map((b) => (b ? "P" : ".")).join("")}  rmse=${h.rmse.toFixed(3)}`,
    );
  });
  const est = 90 * barPass / (3 * Math.max(1, nb)) + 10 * (nn ? nonePass / nn : 0);
  const mix = (Object.keys(HIDDEN_MIX) as WeekKind[]).reduce((acc, k) => {
    const a = byK[k];
    return acc + HIDDEN_MIX[k] * (a.reduce((x, y) => x + y, 0) / Math.max(1, a.length));
  }, 0);
  if (verbose) {
    console.log(rows.join("\n"));
    console.log(`bar passes ${barPass}/${3 * nb}, none passes ${nonePass}/${nn}, dev passes (0.4) ${dev}/12`);
  }
  return { est, mix, barPass, nonePass, dev };
}

const modelLabel = useSingle ? `single ${JSON.stringify(singleParams)}` : `v2 ensemble (${specs.length} GBMs, ${specs.reduce((a, s) => a + s.nTrees, 0)} trees)`;
console.log(`${modelLabel}  CV rmse ${Math.sqrt(se / cnt).toFixed(4)}`);

const bayesRes = summarize((h, idx) => {
  const tr = held.filter((_, i) => i !== idx);
  const pol = fitBayesPolicy(
    tr.map((t) => ({ kind: kind4(t.w.breakouts.length), E: t.E, Y: t.Y, M: t.M })),
    residSigma(tr), temp, extraMean,
  );
  return decideBayes(h.E, h.Y, h.w.games, h.preds, pol);
}, !opt.policy);
console.log(`V2_BAYES   EST_HIDDEN ${bayesRes.est.toFixed(2)}  EST_MIX ${bayesRes.mix.toFixed(2)}  bars ${bayesRes.barPass}/27  none ${bayesRes.nonePass}/3`);

const legRes = summarize((h) => classifyWeek(h.E, h.Y, h.M, legacyPolicy), Boolean(opt.policy));
console.log(`V1_LEGACY  EST_HIDDEN ${legRes.est.toFixed(2)}  EST_MIX ${legRes.mix.toFixed(2)}  bars ${legRes.barPass}/27  none ${legRes.nonePass}/3`);

if (opt.sweep) {
  for (const kq of [1, 2, 3, 4]) for (const kn of [3, 4, 5, 6, 8]) for (const kv of [8, 10]) {
    const e = summarize((h) => classifyWeek(h.E, h.Y, h.M, { ...legacyPolicy, kQuiet: kq, kNormal: kn, kViral: kv }), false);
    console.log(`kQuiet=${kq} kNormal=${kn} kViral=${kv}  est=${e.est.toFixed(2)} mix=${e.mix.toFixed(2)} bars=${e.barPass} dev=${e.dev}`);
  }
}
