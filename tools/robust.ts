// Robust evaluation harness: (a) 100% honest nested LOWO CV on the 12 real weeks (equal- and hidden-mix-weighted)
// and (b) 510+ seeded synthetic weeks in hidden-mix proportions, with paired diff ± SE vs `mid (2/5/10)`.
// Usage: node tools/robust.ts ['{"mult":30,"seed":20261205,"rules":[...],"verbose":false}']
import { readFileSync } from "node:fs";
import { loadAll, score } from "./data.ts";
import type { Week } from "./data.ts";
import { loadCache } from "./cvcache.ts";
import { weekSignals, rankIds, margin } from "./features.ts";
import type { Game } from "./features.ts";
import { predict } from "./gbm.ts";
import type { Model } from "./gbm.ts";
import { Phi, condExp, fitBayesPolicy, decideBayes } from "./policy.ts";
import type { Kind } from "./policy.ts";
import { generateMixSuite, KINDS, HIDDEN_MIX } from "./synth.ts";

export type Sig = {
  E: number; Y: number; M: number; S: number; ps: number[];
  expScore: number[]; expPass: number[]; ce: Record<"quiet" | "normal" | "viral", Float64Array>;
  games: Game[]; preds: number[]; sigma: number;
};
export type TrainItem = { week: Week; preds: number[]; kind: Kind; sig: Sig };
export type Rule = (tr: TrainItem[], sig: Sig) => { type: string; k: number };

const ALL_KINDS: Kind[] = ["none", "quiet", "normal", "viral"];
const K_OF: Record<string, number> = { none: 0, quiet: 2, normal: 5, viral: 10 };
const PRIOR: Record<Kind, number> = { none: 2 / 17, quiet: 6 / 17, normal: 3 / 17, viral: 6 / 17 };
const IDCG = Array.from({ length: 11 }, (_, k) => { let s = 0; for (let i = 1; i <= k; i++) s += 1 / Math.log2(i + 1); return s; });
export const kindOf = (nb: number): Kind => (nb === 0 ? "none" : nb <= 3 ? "quiet" : nb <= 8 ? "normal" : "viral");

export function residSigma(tr: { week: Week; preds: number[] }[]): number {
  let s = 0, n = 0;
  for (const t of tr) t.week.games.forEach((g, i) => {
    if (g.visits < 25000 && Math.abs(margin(t.preds[i], g.visits)) <= 2) { s += (t.week.y[i] - t.preds[i]) ** 2; n++; }
  });
  return n ? Math.sqrt(s / n) : 0.72;
}

function uncondExp(ps: number[], extraMean = 0.35) {
  const top = ps.slice(0, 10), tail = ps.slice(10);
  let tailD = new Float64Array(11); tailD[0] = 1;
  for (const p of tail) if (p > 1e-4) {
    const nxt = new Float64Array(11);
    for (let c = 0; c <= 10; c++) { nxt[c] += tailD[c] * (1 - p); nxt[Math.min(10, c + 1)] += tailD[c] * p; }
    tailD = nxt;
  }
  if (extraMean > 1e-4) {
    const nxt = new Float64Array(11); let pPoi = Math.exp(-extraMean);
    for (let j = 0; j <= 10; j++) { if (j > 0) pPoi *= extraMean / j; for (let c = 0; c <= 10; c++) nxt[Math.min(10, c + j)] += tailD[c] * pPoi; }
    tailD = nxt;
  }
  const m = top.length, states = 1 << m, w = top.map((_, i) => 1 / Math.log2(i + 2));
  const expScore = new Array<number>(11).fill(0), expPass = new Array<number>(11).fill(0), gains = new Float64Array(11);
  for (let mask = 0; mask < states; mask++) {
    let pr = 1, hitsTop = 0, g = 0;
    for (let i = 0; i < m; i++) { if ((mask >> i) & 1) { pr *= top[i]; hitsTop++; g += w[i]; } else pr *= 1 - top[i]; gains[i + 1] = g; }
    if (pr < 1e-12) continue;
    for (let k = m + 1; k <= 10; k++) gains[k] = g;
    for (let tc = 0; tc <= 10; tc++) {
      const pAll = pr * tailD[tc]; if (pAll < 1e-12) continue;
      const tot = Math.min(10, hitsTop + tc);
      if (tot === 0) { expScore[0] += pAll; expPass[0] += 5 * pAll; continue; }
      for (let k = 1; k <= 10; k++) {
        const sc = gains[k] / IDCG[Math.max(k, tot)];
        expScore[k] += pAll * sc;
        expPass[k] += pAll * 2 * ((sc >= 0.2 ? 1 : 0) + (sc >= 0.4 ? 1 : 0) + (sc >= 0.6 ? 1 : 0));
      }
    }
  }
  return { expScore, expPass };
}

export function extractSig(games: Game[], preds: number[], sigma: number): Sig {
  const { E, Y } = weekSignals(games);
  const ms: number[] = [];
  games.forEach((g, i) => { if (g.visits < 25000) ms.push(margin(preds[i], g.visits)); });
  ms.sort((a, b) => b - a);
  const ps = ms.map((m) => Phi(m / sigma));
  const { expScore, expPass } = uncondExp(ps, 0.35);
  return { E, Y, M: ms.length ? ms[0] : -10, S: ps.reduce((a, b) => a + b, 0), ps, expScore, expPass, ce: condExp(ps, 0.35), games, preds, sigma };
}

export const passValue = (sc: number, isNone: boolean) =>
  isNone ? (sc === 1 ? 5 : 0) : (6 * ((sc >= 0.2 - 1e-12 ? 1 : 0) + (sc >= 0.4 - 1e-12 ? 1 : 0) + (sc >= 0.6 - 1e-12 ? 1 : 0))) / 3;

export function summarize(items: { kind: Kind; sc: number }[], base?: { kind: Kind; sc: number }[]) {
  const byK: Record<Kind, number[]> = { quiet: [], normal: [], viral: [], none: [] };
  const diffK: Record<Kind, number[]> = { quiet: [], normal: [], viral: [], none: [] };
  let barPass = 0, nb = 0, nonePass = 0, nn = 0;
  items.forEach((it, idx) => {
    const pv = passValue(it.sc, it.kind === "none"); byK[it.kind].push(pv);
    if (base) diffK[it.kind].push(pv - passValue(base[idx].sc, base[idx].kind === "none"));
    if (it.kind === "none") { nn++; if (it.sc === 1) nonePass++; }
    else { nb++; barPass += [0.2, 0.4, 0.6].filter((b) => it.sc >= b - 1e-12).length; }
  });
  const eq = 90 * barPass / (3 * Math.max(1, nb)) + 10 * (nn ? nonePass / nn : 0);
  let mix = 0, varS = 0, dMix = 0, dVar = 0;
  const meanK: Record<Kind, number> = { quiet: 0, normal: 0, viral: 0, none: 0 };
  for (const k of KINDS) {
    const a = byK[k], m = a.reduce((x, y) => x + y, 0) / Math.max(1, a.length);
    meanK[k] = m; mix += HIDDEN_MIX[k] * m;
    varS += (HIDDEN_MIX[k] ** 2) * (a.length > 1 ? a.reduce((s, x) => s + (x - m) ** 2, 0) / (a.length - 1) / a.length : 0);
    if (base) {
      const d = diffK[k], dm = d.reduce((x, y) => x + y, 0) / Math.max(1, d.length);
      dMix += HIDDEN_MIX[k] * dm;
      dVar += (HIDDEN_MIX[k] ** 2) * (d.length > 1 ? d.reduce((s, x) => s + (x - dm) ** 2, 0) / (d.length - 1) / d.length : 0);
    }
  }
  return { eq, mix, se: Math.sqrt(varS), dMix, dSe: Math.sqrt(dVar), meanK };
}

const hiLo = (tr: TrainItem[], f: "E" | "Y" | "M", lo: Kind[], hi: Kind[]) => {
  const v = (ks: Kind[]) => tr.filter((t) => ks.includes(t.kind)).map((t) => t.sig[f]).filter(Number.isFinite);
  return (Math.max(...v(lo)) + Math.min(...v(hi))) / 2;
};

function postEYM(tr: TrainItem[], s: Sig, temp = 2): Record<Kind, number> {
  const pol = fitBayesPolicy(tr.map((t) => ({ kind: t.kind, E: t.sig.E, Y: t.sig.Y, M: t.sig.M })), s.sigma, temp);
  const vec = [s.E, s.Y, s.M], ll: Record<string, number> = {};
  for (const c of ALL_KINDS) { let v = 0; for (let j = 0; j < 3; j++) if (Number.isFinite(vec[j])) v -= 0.5 * ((vec[j] - pol.mu[c][j]) / pol.sds[j]) ** 2; ll[c] = v / temp; }
  const mx = Math.max(...ALL_KINDS.map((c) => ll[c]));
  const w = ALL_KINDS.map((c) => PRIOR[c] * Math.exp(ll[c] - mx)), z = w.reduce((a, b) => a + b, 0);
  const P: Record<string, number> = {}; ALL_KINDS.forEach((c, i) => (P[c] = w[i] / z));
  return P as Record<Kind, number>;
}

function barTable(tr: TrainItem[]): Record<Kind, number[]> {
  const tab: Record<string, number[]> = { none: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
  for (const c of ["quiet", "normal", "viral"] as Kind[]) {
    const rows = tr.filter((t) => t.kind === c); tab[c] = [0];
    for (let k = 1; k <= 10; k++) {
      let f = 0;
      for (const r of rows) { const sc = score(rankIds(r.week.games, r.preds, k).ids, r.week.breakouts); f += [0.2, 0.4, 0.6].filter((b) => sc >= b - 1e-12).length / 3; }
      tab[c].push(f / Math.max(1, rows.length));
    }
  }
  return tab as Record<Kind, number[]>;
}

export const ruleFixed: Rule = (_tr, s) => {
  const votes = (s.E < -0.016 ? 1 : 0) + (s.Y < 0.075 ? 1 : 0) + (s.M < -0.44 ? 1 : 0);
  const type = votes >= 2 ? "none" : s.E > 0.015 ? "viral" : s.E < -0.001 ? "quiet" : "normal";
  return { type, k: K_OF[type] };
};

export const ruleMid = (kQ = 2, kN = 5, kV = 10): Rule => (tr, s) => {
  const o: Kind[] = ["quiet", "normal", "viral"];
  const eN = hiLo(tr, "E", ["none"], o), yN = hiLo(tr, "Y", ["none"], o), mN = hiLo(tr, "M", ["none"], o);
  const eV = hiLo(tr, "E", ["quiet", "normal"], ["viral"]), eQ = hiLo(tr, "E", ["quiet"], ["normal"]);
  const votes = (s.E < eN ? 1 : 0) + (s.Y < yN ? 1 : 0) + (s.M < mN ? 1 : 0);
  const type = votes >= 2 ? "none" : s.E > eV ? "viral" : s.E < eQ ? "quiet" : "normal";
  return { type, k: type === "none" ? 0 : type === "quiet" ? kQ : type === "normal" ? kN : kV };
};

export const ruleEvNone = (qnEV = false, noneMargin = 0): Rule => (tr, s) => {
  const P = postEYM(tr, s, 2), tab = barTable(tr), cands = qnEV ? [2, 3, 4, 5, 10] : [2, 5, 10];
  let bestK = 2, bestV = -1;
  for (const k of cands) { const v = 6 * (P.quiet * tab.quiet[k] + P.normal * tab.normal[k] + P.viral * tab.viral[k]); if (v > bestV + 1e-12) { bestV = v; bestK = k; } }
  if (5 * P.none > bestV + noneMargin) return { type: "none", k: 0 };
  if (qnEV) return { type: (["quiet", "normal", "viral"] as Kind[]).reduce((b, c) => (P[c] > P[b] ? c : b), "quiet"), k: bestK };
  const eV = hiLo(tr, "E", ["quiet", "normal"], ["viral"]), eQ = hiLo(tr, "E", ["quiet"], ["normal"]);
  const type = s.E > eV ? "viral" : s.E < eQ ? "quiet" : "normal";
  return { type, k: K_OF[type] };
};

export const ruleProbK = (mode: "score" | "bars", gate: "mid" | "ev"): Rule => (tr, s) => {
  const valsK = mode === "score" ? s.expScore : s.expPass;
  let bestK = 1, bestV = -1;
  for (let k = 1; k <= 10; k++) if (valsK[k] > bestV + 1e-12) { bestV = valsK[k]; bestK = k; }
  if (gate === "mid") {
    const r = ruleMid()(tr, s);
    return r.type === "none" ? { type: "none", k: 0 } : r.type === "viral" ? { type: "viral", k: 10 } : { type: r.type, k: bestK };
  }
  const P = postEYM(tr, s, 2);
  if (5 * P.none > (1 - P.none) * Math.max(...s.expPass.slice(1))) return { type: "none", k: 0 };
  return { type: (["quiet", "normal", "viral"] as Kind[]).reduce((b, c) => (P[c] > P[b] ? c : b), "quiet"), k: P.viral > 0.7 ? 10 : bestK };
};

export const ruleCondPass = (noneMargin = 0): Rule => (tr, s) => {
  if (noneMargin === 0) {
    const pol = fitBayesPolicy(tr.map((t) => ({ kind: t.kind, E: t.sig.E, Y: t.sig.Y, M: t.sig.M })), s.sigma, 2, 0.35);
    return decideBayes(s.E, s.Y, s.games, s.preds, pol);
  }
  const P = postEYM(tr, s, 2);
  let bestK = 0, bestV = 5 * P.none - noneMargin;
  for (let k = 1; k <= 10; k++) { const v = P.quiet * s.ce.quiet[k] + P.normal * s.ce.normal[k] + P.viral * s.ce.viral[k]; if (v > bestV + 1e-12) { bestV = v; bestK = k; } }
  return { type: bestK === 0 ? "none" : "bk", k: bestK };
};

export const RULES: Record<string, Rule> = {
  "fixed (v1 cuts)": ruleFixed, "mid (2/5/10)": ruleMid(2, 5, 10), "mid (3/5/10)": ruleMid(3, 5, 10),
  "evNone": ruleEvNone(false, 0), "evNone+m0.5": ruleEvNone(false, 0.5), "evQN": ruleEvNone(true, 0),
  "probScore+mid": ruleProbK("score", "mid"), "probBars+ev": ruleProbK("bars", "ev"),
  "condPass (v2)": ruleCondPass(0), "condPass+m0.5": ruleCondPass(0.5),
};

export function runSuite(rules: Record<string, Rule>, mult = 30, seed = 20261205, verbose = false) {
  const weeks = loadAll(), cache = loadCache(weeks);
  const raw = JSON.parse(readFileSync(new URL("../model.json", import.meta.url), "utf8"));
  const m: Model = { base: raw.base, trees: raw.trees }, t0 = Date.now();
  const { weeks: syn } = generateMixSuite(mult, seed);
  const synPreds = syn.map((w) => w.X.map((x) => predict(m, x)));
  const folds = weeks.map((w, f) => {
    const trRaw = weeks.map((t, i) => ({ week: t, preds: cache.inner[f][i] as number[] })).filter((_, i) => i !== f);
    const sig0 = residSigma(trRaw);
    const tr: TrainItem[] = trRaw.map((t) => ({ ...t, kind: kindOf(t.week.breakouts.length), sig: extractSig(t.week.games, t.preds, sig0) }));
    return { w, tr, sig: extractSig(w.games, cache.outer[f], sig0), preds: cache.outer[f] };
  });
  const fullRaw = weeks.map((w, i) => ({ week: w, preds: cache.outer[i] })), fullSig = residSigma(fullRaw);
  const fullTr: TrainItem[] = fullRaw.map((t) => ({ ...t, kind: kindOf(t.week.breakouts.length), sig: extractSig(t.week.games, t.preds, fullSig) }));
  const synSigs = syn.map((w, i) => extractSig(w.games, synPreds[i], fullSig));
  console.log(`Prepared ${syn.length} synthetic weeks (mult=${mult}, seed=${seed}) in ${Date.now() - t0} ms`);
  const evalOne = (rule: Rule) => ({
    realItems: folds.map((f) => { const c = rule(f.tr, f.sig); return { id: f.w.id, kind: kindOf(f.w.breakouts.length), k: c.k, sc: score(rankIds(f.w.games, f.preds, c.k).ids, f.w.breakouts) }; }),
    synItems: syn.map((w, i) => { const c = rule(fullTr, synSigs[i]); return { kind: w.kind, k: c.k, sc: score(rankIds(w.games, synPreds[i], c.k).ids, w.breakouts) }; }),
  });
  const base = evalOne(ruleMid(2, 5, 10));
  console.log(`${"rule".padEnd(18)} | ${"CV eq".padStart(6)} | ${"CV mix".padStart(6)} | ${`SYN (${syn.length})`.padStart(12)} | ${"Δvs mid (±SE)".padStart(14)} | Q/N/V/0 (max 6/6/6/5)`);
  console.log("-".repeat(92));
  for (const [name, rule] of Object.entries(rules)) {
    const { realItems, synItems } = evalOne(rule);
    const r = summarize(realItems, base.realItems), s = summarize(synItems, base.synItems);
    const kStr = `${s.meanK.quiet.toFixed(2)}/${s.meanK.normal.toFixed(2)}/${s.meanK.viral.toFixed(2)}/${s.meanK.none.toFixed(2)}`;
    console.log(`${name.padEnd(18)} | ${r.eq.toFixed(2).padStart(6)} | ${r.mix.toFixed(2).padStart(6)} | ${(s.mix.toFixed(2) + " ±" + s.se.toFixed(2)).padStart(12)} | ${((s.dMix >= 0 ? "+" : "") + s.dMix.toFixed(2) + " ±" + s.dSe.toFixed(2)).padStart(14)} | ${kStr}`);
    if (verbose) console.log("  real:", realItems.map((x) => `${x.id}:k${x.k}=${x.sc.toFixed(2)}`).join(" "));
  }
}

if (import.meta.url === new URL(process.argv[1], "file://").href) {
  const opt = process.argv[2] ? JSON.parse(process.argv[2]) : {};
  const chosen: Record<string, Rule> = {};
  for (const n of opt.rules || Object.keys(RULES)) if (RULES[n]) chosen[n] = RULES[n];
  runSuite(chosen, Number(opt.mult) || 30, Number(opt.seed) || 20261205, !!opt.verbose);
}
