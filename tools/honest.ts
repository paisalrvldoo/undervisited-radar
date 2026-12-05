// Honest 100% nested leave-one-week-out CV of week-type / K-selection rules on the 12 practice weeks
// using the cached v2 26-feature 3-GBM ensemble predictions (tools/cvcache.ts, 132 fits).
// Reports the shipped v2 Bayes-conditioned policy (`bayes:v2`, tools/policy.ts) alongside historical v1
// baseline rules. Superseded by tools/robust.ts, which adds the 510-week synthetic suite and paired SEs.
// Usage: node tools/honest.ts ['{"rules":["bayes:v2","mid","nc:EYM",...],"verbose":true}']
import { loadAll, score, kind4 } from "./data.ts";
import type { Week, WeekKind } from "./data.ts";
import { loadCache } from "./cvcache.ts";
import { weekSignals, rankIds, margin } from "./features.ts";
import { Phi, fitBayesPolicy, decideBayes } from "./policy.ts";
import type { Kind } from "./policy.ts";

export { kind4, Phi };
export type Sig = Record<string, number>;
export type Train = { sig: Sig; kind: string; week: Week; preds: number[] }[];
export type FoldCtx = { week: Week; preds: number[]; sigma: number };
export type Rule = (tr: Train, sig: Sig, ctx?: FoldCtx) => { type: string; k: number };

const KINDS = ["none", "quiet", "normal", "viral"];
const HIDDEN_MIX: Record<WeekKind, number> = { quiet: 6, normal: 3, viral: 6, none: 2 };
const K_OF: Record<string, number> = { none: 0, quiet: 2, normal: 5, viral: 10 };
const RANGE: Record<string, [number, number]> = { none: [0, 0], quiet: [2, 4], normal: [4, 8], viral: [11, 18] };

// Week signals: E (spike-free v2 drift), Y (young p90 slope), M = top margin, S = expected #breakouts, P = top-5 mean prob.
export function signals(w: Week, preds: number[], sigma: number): Sig {
  const { E, Y } = weekSignals(w.games);
  const ms: number[] = [];
  w.games.forEach((g, i) => { if (g.visits < 25000) ms.push(margin(preds[i], g.visits)); });
  ms.sort((a, b) => b - a);
  const p = ms.map((m) => Phi(m / sigma));
  const S = p.reduce((a, b) => a + b, 0);
  return { E, Y, M: ms.length ? ms[0] : -10, S, P: p.slice(0, 5).reduce((a, b) => a + b, 0) / 5 };
}

// Residual sigma of ln(1+future30) on eligible games near the 100k line (|margin| <= 2), from the training weeks.
function residSigma(tr: { week: Week; preds: number[] }[]): number {
  let s = 0, n = 0;
  for (const t of tr) t.week.games.forEach((g, i) => {
    if (g.visits >= 25000 || Math.abs(margin(t.preds[i], g.visits)) > 2) return;
    s += (t.week.y[i] - t.preds[i]) ** 2; n++;
  });
  return n ? Math.sqrt(s / n) : 0.72;
}

const mid = (a: number, b: number) => (a + b) / 2;
const vals = (tr: Train, f: string, ks: string[]) => tr.filter((t) => ks.includes(t.kind)).map((t) => t.sig[f]).filter(Number.isFinite);
const hiLo = (tr: Train, f: string, lo: string[], hi: string[]) => mid(Math.max(...vals(tr, f, lo)), Math.min(...vals(tr, f, hi)));

// Shipped v2 Bayes-conditioned expected-pass-value policy (tools/policy.ts), refitted strictly inside each fold.
export const ruleBayes = (temp = 2, extraMean = 0.35): Rule => (tr, s, ctx) => {
  if (!ctx) throw new Error("ruleBayes requires fold context (week, preds, sigma)");
  const rows = tr.map((t) => ({ kind: t.kind as Kind, E: t.sig.E, Y: t.sig.Y, M: t.sig.M }));
  const pol = fitBayesPolicy(rows, ctx.sigma, temp, extraMean);
  return decideBayes(s.E, s.Y, ctx.week.games, ctx.preds, pol);
};

// Legacy v1 midpoint rule, refitted: each cutoff is the midpoint between neighbouring classes' extreme values.
export const ruleMid: Rule = (tr, s) => {
  const others = ["quiet", "normal", "viral"];
  const eN = hiLo(tr, "E", ["none"], others), yN = hiLo(tr, "Y", ["none"], others), mN = hiLo(tr, "M", ["none"], others);
  const eV = hiLo(tr, "E", ["quiet", "normal"], ["viral"]), eQ = hiLo(tr, "E", ["quiet"], ["normal"]);
  const votes = (s.E < eN ? 1 : 0) + (s.Y < yN ? 1 : 0) + (s.M < mN ? 1 : 0);
  const type = votes >= 2 ? "none" : s.E > eV ? "viral" : s.E < eQ ? "quiet" : "normal";
  return { type, k: K_OF[type] };
};

// Fixed v1 fallback constants (DEFAULT_POLICY, not refitted; superseded by bayes:v2 in main.ts).
export const ruleFixed: Rule = (_tr, s) => {
  const votes = (s.E < -0.016 ? 1 : 0) + (s.Y < 0.075 ? 1 : 0) + (s.M < -0.44 ? 1 : 0);
  const type = votes >= 2 ? "none" : s.E > 0.015 ? "viral" : s.E < -0.001 ? "quiet" : "normal";
  return { type, k: K_OF[type] };
};

// Class means and pooled within-class sd per feature (diagonal LDA statistics).
function classStats(tr: Train, feats: string[]) {
  const mu: Record<string, number[]> = {};
  const sd = feats.map(() => 0); const cnt = feats.map(() => 0);
  for (const c of KINDS) {
    const rows = tr.filter((t) => t.kind === c);
    mu[c] = feats.map((f) => { const v = rows.map((r) => r.sig[f]).filter(Number.isFinite); return v.reduce((a, b) => a + b, 0) / Math.max(1, v.length); });
    feats.forEach((f, j) => rows.forEach((r) => { if (Number.isFinite(r.sig[f])) { sd[j] += (r.sig[f] - mu[c][j]) ** 2; cnt[j]++; } }));
  }
  return { mu, sd: sd.map((v, j) => Math.sqrt(v / Math.max(1, cnt[j] - KINDS.length)) || 1) };
}

function logLik(tr: Train, feats: string[], s: Sig): Record<string, number> {
  const { mu, sd } = classStats(tr, feats);
  const out: Record<string, number> = {};
  for (const c of KINDS) out[c] = feats.reduce((a, f, j) => (Number.isFinite(s[f]) ? a - 0.5 * ((s[f] - mu[c][j]) / sd[j]) ** 2 : a), 0);
  return out;
}

// Nearest centroid on standardized signals.
export const ruleNC = (feats: string[]): Rule => (tr, s) => {
  const ll = logLik(tr, feats, s);
  const type = KINDS.reduce((b, c) => (ll[c] > ll[b] ? c : b), "none");
  return { type, k: K_OF[type] };
};

// Training-week bar fraction of the top-k list, per class: the payoff table for legacy v1 expected-points rules.
function barTable(tr: Train): Record<string, number[]> {
  const tab: Record<string, number[]> = {};
  for (const c of KINDS.slice(1)) {
    const rows = tr.filter((t) => t.kind === c);
    tab[c] = [0];
    for (let k = 1; k <= 10; k++) {
      let f = 0;
      for (const r of rows) { const sc = score(rankIds(r.week.games, r.preds, k).ids, r.week.breakouts); f += [0.2, 0.4, 0.6].filter((b) => sc >= b - 1e-12).length / 3; }
      tab[c].push(f / Math.max(1, rows.length));
    }
  }
  return tab;
}

// Legacy v1 soft posterior (prior none 2/17, else 5/17 each) maximizing expected points over empirical barTable.
export const ruleEV = (feats: string[], temp = 1): Rule => (tr, s) => {
  const ll = logLik(tr, feats, s);
  const prior: Record<string, number> = { none: 2 / 17, quiet: 5 / 17, normal: 5 / 17, viral: 5 / 17 };
  const mx = Math.max(...KINDS.map((c) => ll[c] / temp));
  const w = KINDS.map((c) => prior[c] * Math.exp(ll[c] / temp - mx)); const z = w.reduce((a, b) => a + b, 0);
  const P: Record<string, number> = {}; KINDS.forEach((c, i) => (P[c] = w[i] / z));
  const tab = barTable(tr);
  let best = 0, bestV = 5 * P.none;
  for (let k = 1; k <= 10; k++) {
    const v = 6 * (P.quiet * tab.quiet[k] + P.normal * tab.normal[k] + P.viral * tab.viral[k]);
    if (v > bestV + 1e-12) { bestV = v; best = k; }
  }
  const type = KINDS.reduce((b, c) => (P[c] > P[b] ? c : b), "none");
  return { type: best === 0 ? "none" : type, k: best };
};

// Same type as `base`, but K = expected #breakouts S clamped to the type's range (and to 10).
export const ruleKS = (base: Rule): Rule => (tr, s, ctx) => {
  const r = base(tr, s, ctx);
  if (r.type === "none") return r;
  const [lo, hi] = RANGE[r.type];
  return { type: r.type, k: Math.min(10, Math.max(1, Math.round(Math.min(hi, Math.max(lo, s.S))))) };
};

// Legacy v1 soft posterior restricted to the fixed type lists {[], 2, 5, 10}.
export const ruleEVfix = (feats: string[]): Rule => (tr, s) => {
  const ll = logLik(tr, feats, s);
  const prior: Record<string, number> = { none: 2 / 17, quiet: 5 / 17, normal: 5 / 17, viral: 5 / 17 };
  const mx = Math.max(...KINDS.map((c) => ll[c]));
  const w = KINDS.map((c) => prior[c] * Math.exp(ll[c] - mx)); const z = w.reduce((a, b) => a + b, 0);
  const P: Record<string, number> = {}; KINDS.forEach((c, i) => (P[c] = w[i] / z));
  const tab = barTable(tr);
  let best = "none", bestV = 5 * P.none;
  for (const c of KINDS.slice(1)) {
    const k = K_OF[c], v = 6 * (P.quiet * tab.quiet[k] + P.normal * tab.normal[k] + P.viral * tab.viral[k]);
    if (v > bestV + 1e-12) { bestV = v; best = c; }
  }
  return { type: best, k: K_OF[best] };
};

// Legacy v1 midpoint rule with K per type refitted in-fold (most training bars; viral stays 10).
export const ruleMidK: Rule = (tr, s) => {
  const r = ruleMid(tr, s);
  if (r.type === "none" || r.type === "viral") return r;
  const tab = barTable(tr)[r.type];
  let k = 1; for (let j = 2; j <= 10; j++) if (tab[j] > tab[k] + 1e-12) k = j;
  return { type: r.type, k };
};

export const RULES: Record<string, Rule> = {
  "bayes:v2": ruleBayes(2, 0.35),
  "evfix:EYM": ruleEVfix(["E", "Y", "M"]), "evfix:EY": ruleEVfix(["E", "Y"]), "evfix:EYMS": ruleEVfix(["E", "Y", "M", "S"]),
  midK: ruleMidK,
  fixed: ruleFixed, mid: ruleMid,
  "nc:EYM": ruleNC(["E", "Y", "M"]), "nc:EYMS": ruleNC(["E", "Y", "M", "S"]), "nc:EYMP": ruleNC(["E", "Y", "M", "P"]),
  "nc:EY": ruleNC(["E", "Y"]), "nc:E": ruleNC(["E"]),
  "ev:EYM": ruleEV(["E", "Y", "M"]), "ev:EYM:t4": ruleEV(["E", "Y", "M"], 4), "ev:EYMS": ruleEV(["E", "Y", "M", "S"]),
  "ev:EY": ruleEV(["E", "Y"]), "ev:E": ruleEV(["E"]),
  "ks:mid": ruleKS(ruleMid), "ks:nc:EYM": ruleKS(ruleNC(["E", "Y", "M"])),
};

export function honestCV(rule: Rule, verbose = false) {
  const weeks = loadAll();
  const cache = loadCache(weeks);
  let barPass = 0, nb = 0, nonePass = 0, nn = 0; const rows: string[] = [];
  const byK: Record<WeekKind, number[]> = { quiet: [], normal: [], viral: [], none: [] };
  weeks.forEach((w, f) => {
    const trRaw = weeks.map((t, i) => ({ week: t, preds: cache.inner[f][i] as number[] })).filter((_, i) => i !== f);
    const sigma = residSigma(trRaw);
    const tr: Train = trRaw.map((t) => ({ ...t, kind: kind4(t.week.breakouts.length), sig: signals(t.week, t.preds, sigma) }));
    const s = signals(w, cache.outer[f], sigma);
    const c = rule(tr, s, { week: w, preds: cache.outer[f], sigma });
    const sc = score(rankIds(w.games, cache.outer[f], c.k).ids, w.breakouts);
    const bars = [0.2, 0.4, 0.6].map((b) => sc >= b - 1e-12);
    const k4 = kind4(w.breakouts.length);
    if (k4 === "none") { nn++; if (sc === 1) nonePass++; byK.none.push(sc === 1 ? 5 : 0); }
    else { const bp = bars.filter(Boolean).length; nb++; barPass += bp; byK[k4].push(2 * bp); }
    rows.push(`${w.id} ${k4.padEnd(6)} ${String(w.breakouts.length).padStart(2)}  E=${s.E.toFixed(4)} Y=${s.Y.toFixed(3)} M=${s.M.toFixed(2)} S=${s.S.toFixed(1)} P=${s.P.toFixed(2)} sig=${sigma.toFixed(3)} -> ${c.type.padEnd(6)} k=${String(c.k).padStart(2)} score=${sc.toFixed(3)} ${bars.map((b) => (b ? "P" : ".")).join("")}`);
  });
  const est = 90 * barPass / (3 * Math.max(1, nb)) + 10 * (nn ? nonePass / nn : 0);
  const mix = (Object.keys(HIDDEN_MIX) as WeekKind[]).reduce((acc, k) => {
    const a = byK[k];
    return acc + HIDDEN_MIX[k] * (a.reduce((x, y) => x + y, 0) / Math.max(1, a.length));
  }, 0);
  if (verbose) console.log(rows.join("\n"));
  return { est, mix, barPass, nb, nonePass, nn };
}

if (import.meta.url === new URL(process.argv[1], "file://").href) {
  const opt = process.argv[2] ? JSON.parse(process.argv[2]) : {};
  for (const name of opt.rules || Object.keys(RULES)) {
    if (opt.verbose) console.log(`--- ${name}`);
    const r = honestCV(RULES[name], !!opt.verbose);
    console.log(`${name.padEnd(12)} HONEST_EST ${r.est.toFixed(2)}  MIX_EST ${r.mix.toFixed(2)}  bars ${r.barPass}/${3 * r.nb}  none ${r.nonePass}/${r.nn}`);
  }
}
