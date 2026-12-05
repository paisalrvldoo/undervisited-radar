// Honest leave-one-week-out CV of week-type rules: every cutoff / centroid / K is fitted on the 11 training
// weeks of each fold (their model-based signals come from nested inner predictions, tools/cvcache.ts), then
// applied to the held-out week, whose ranking uses the outer-fold predictions.
// Usage: node tools/honest.ts ['{"rules":["mid","nc:EYM",...],"verbose":true}']
import { loadAll, score } from "./data.ts";
import type { Week } from "./data.ts";
import { loadCache } from "./cvcache.ts";
import { weekSignals, rankIds, margin } from "./features.ts";

export type Sig = Record<string, number>;
export type Train = { sig: Sig; kind: string; week: Week; preds: number[] }[];
export type Rule = (tr: Train, sig: Sig) => { type: string; k: number };

const KINDS = ["none", "quiet", "normal", "viral"];
const K_OF: Record<string, number> = { none: 0, quiet: 2, normal: 5, viral: 10 };
const RANGE: Record<string, [number, number]> = { none: [0, 0], quiet: [2, 4], normal: [4, 8], viral: [11, 18] };
export const kind4 = (nb: number): string => (nb === 0 ? "none" : nb <= 3 ? "quiet" : nb <= 8 ? "normal" : "viral");

function erf(x: number): number { // Abramowitz-Stegun 7.1.26
  const s = x < 0 ? -1 : 1; x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x));
}
export const Phi = (z: number): number => 0.5 * (1 + erf(z / Math.SQRT2));

// Week signals: E, Y (model-free), M = top margin, S = expected #breakouts, P = mean prob of top 5.
export function signals(w: Week, preds: number[], sigma: number): Sig {
  const { E, Y } = weekSignals(w.games);
  const ms: number[] = [];
  w.games.forEach((g, i) => { if (g.visits < 25000) ms.push(margin(preds[i], g.visits)); });
  ms.sort((a, b) => b - a);
  const p = ms.map((m) => Phi(m / sigma));
  const S = p.reduce((a, b) => a + b, 0);
  return { E, Y, M: ms.length ? ms[0] : -10, S, P: p.slice(0, 5).reduce((a, b) => a + b, 0) / 5 };
}

// Residual sigma of ln(1+future30) on eligible games near the 100k line (|margin| < 2), from the training weeks.
function residSigma(tr: { week: Week; preds: number[] }[]): number {
  let s = 0, n = 0;
  for (const t of tr) t.week.games.forEach((g, i) => {
    if (g.visits >= 25000 || Math.abs(margin(t.preds[i], g.visits)) > 2) return;
    s += (t.week.y[i] - t.preds[i]) ** 2; n++;
  });
  return n ? Math.sqrt(s / n) : 0.6;
}

const mid = (a: number, b: number) => (a + b) / 2;
const vals = (tr: Train, f: string, ks: string[]) => tr.filter((t) => ks.includes(t.kind)).map((t) => t.sig[f]).filter(Number.isFinite);
const hiLo = (tr: Train, f: string, lo: string[], hi: string[]) => mid(Math.max(...vals(tr, f, lo)), Math.min(...vals(tr, f, hi)));

// Current rule, refitted: each cutoff is the midpoint between the neighbouring classes' extreme values.
export const ruleMid: Rule = (tr, s) => {
  const others = ["quiet", "normal", "viral"];
  const eN = hiLo(tr, "E", ["none"], others), yN = hiLo(tr, "Y", ["none"], others), mN = hiLo(tr, "M", ["none"], others);
  const eV = hiLo(tr, "E", ["quiet", "normal"], ["viral"]), eQ = hiLo(tr, "E", ["quiet"], ["normal"]);
  const votes = (s.E < eN ? 1 : 0) + (s.Y < yN ? 1 : 0) + (s.M < mN ? 1 : 0);
  const type = votes >= 2 ? "none" : s.E > eV ? "viral" : s.E < eQ ? "quiet" : "normal";
  return { type, k: K_OF[type] };
};

// Fixed constants of the current main.ts (not refitted; the optimistic number).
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

// Training-week bar fraction of the top-k list, per class: the payoff table for expected-points decisions.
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

// Soft posterior over week types (prior none 2/17, else 5/17 each), then the action with most expected points:
// [] earns 5 x P(none); top-k earns 6 x sum_c P(c) x barFrac_c(k). temp > 1 flattens the posterior.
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
export const ruleKS = (base: Rule): Rule => (tr, s) => {
  const r = base(tr, s);
  if (r.type === "none") return r;
  const [lo, hi] = RANGE[r.type];
  return { type: r.type, k: Math.min(10, Math.max(1, Math.round(Math.min(hi, Math.max(lo, s.S))))) };
};

// Soft posterior as in ruleEV, but the action set is only the fixed type lists {[], 2, 5, 10}.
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

// Current rule with K per type also refitted in-fold (most training bars; smaller K on ties; viral stays 10).
export const ruleMidK: Rule = (tr, s) => {
  const r = ruleMid(tr, s);
  if (r.type === "none" || r.type === "viral") return r;
  const tab = barTable(tr)[r.type];
  let k = 1; for (let j = 2; j <= 10; j++) if (tab[j] > tab[k] + 1e-12) k = j;
  return { type: r.type, k };
};

export const RULES: Record<string, Rule> = {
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
  weeks.forEach((w, f) => {
    const trRaw = weeks.map((t, i) => ({ week: t, preds: cache.inner[f][i] as number[] })).filter((_, i) => i !== f);
    const sigma = residSigma(trRaw);
    const tr: Train = trRaw.map((t) => ({ ...t, kind: kind4(t.week.breakouts.length), sig: signals(t.week, t.preds, sigma) }));
    const s = signals(w, cache.outer[f], sigma);
    const c = rule(tr, s);
    const sc = score(rankIds(w.games, cache.outer[f], c.k).ids, w.breakouts);
    const bars = [0.2, 0.4, 0.6].map((b) => sc >= b - 1e-12);
    if (w.breakouts.length) { nb++; barPass += bars.filter(Boolean).length; } else { nn++; if (sc === 1) nonePass++; }
    rows.push(`${w.id} ${kind4(w.breakouts.length).padEnd(6)} ${String(w.breakouts.length).padStart(2)}  E=${s.E.toFixed(4)} Y=${s.Y.toFixed(3)} M=${s.M.toFixed(2)} S=${s.S.toFixed(1)} P=${s.P.toFixed(2)} sig=${sigma.toFixed(3)} -> ${c.type.padEnd(6)} k=${String(c.k).padStart(2)} score=${sc.toFixed(3)} ${bars.map((b) => (b ? "P" : ".")).join("")}`);
  });
  const est = 90 * barPass / (3 * Math.max(1, nb)) + 10 * (nn ? nonePass / nn : 0);
  if (verbose) console.log(rows.join("\n"));
  return { est, barPass, nb, nonePass, nn };
}

if (import.meta.url === new URL(process.argv[1], "file://").href) {
  const opt = process.argv[2] ? JSON.parse(process.argv[2]) : {};
  for (const name of opt.rules || Object.keys(RULES)) {
    if (opt.verbose) console.log(`--- ${name}`);
    const r = honestCV(RULES[name], !!opt.verbose);
    console.log(`${name.padEnd(12)} HONEST_EST ${r.est.toFixed(2)}  bars ${r.barPass}/${3 * r.nb}  none ${r.nonePass}/${r.nn}`);
  }
}
