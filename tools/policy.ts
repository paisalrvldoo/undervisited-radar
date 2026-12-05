// Bayes-conditioned expected-pass-value policy for week-type none-gate and list length K.
// Uses exact top-10 enumeration + tail Poisson-binomial conditioned on each week kind's valid breakout range.
import { margin } from "./features.ts";
import type { Game } from "./features.ts";

export type Kind = "none" | "quiet" | "normal" | "viral";
export type BayesPolicy = {
  mu: Record<Kind, [number, number, number]>;
  sds: [number, number, number];
  sigma: number;
  temp: number;
  extraMean: number;
};

const ALL_KINDS: Kind[] = ["none", "quiet", "normal", "viral"];
const PRIOR: Record<Kind, number> = { none: 2 / 17, quiet: 6 / 17, normal: 3 / 17, viral: 6 / 17 };
const RANGE: Record<"quiet" | "normal" | "viral", [number, number]> = {
  quiet: [2, 4], normal: [4, 8], viral: [11, 18],
};
const SD_MIN: [number, number, number] = [0.0025, 0.014, 0.16];
const IDCG = Array.from({ length: 11 }, (_, k) => {
  let s = 0; for (let i = 1; i <= k; i++) s += 1 / Math.log2(i + 1); return s;
});
const r5 = (x: number): number => Number(x.toPrecision(5));

function erf(x: number): number {
  const s = x < 0 ? -1 : 1; x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x));
}
export const Phi = (z: number): number => 0.5 * (1 + erf(z / Math.SQRT2));

export function condExp(ps: number[], extraMean = 0.35): Record<"quiet" | "normal" | "viral", Float64Array> {
  const top = ps.slice(0, 10), tail = ps.slice(10);
  let tailD = new Float64Array(20);
  tailD[0] = 1;
  for (const p of tail) if (p > 1e-4) {
    const nxt = new Float64Array(20);
    for (let c = 0; c < 20; c++) { nxt[c] += tailD[c] * (1 - p); nxt[Math.min(19, c + 1)] += tailD[c] * p; }
    tailD = nxt;
  }
  if (extraMean > 1e-4) {
    const nxt = new Float64Array(20);
    let pPoi = Math.exp(-extraMean);
    for (let j = 0; j <= 10; j++) {
      if (j > 0) pPoi *= extraMean / j;
      for (let c = 0; c < 20; c++) nxt[Math.min(19, c + j)] += tailD[c] * pPoi;
    }
    tailD = nxt;
  }
  const m = top.length, states = 1 << m, w = top.map((_, i) => 1 / Math.log2(i + 2));
  const pass: Record<"quiet" | "normal" | "viral", Float64Array> = {
    quiet: new Float64Array(11), normal: new Float64Array(11), viral: new Float64Array(11),
  };
  const zSum: Record<"quiet" | "normal" | "viral", number> = { quiet: 0, normal: 0, viral: 0 };
  const gains = new Float64Array(11);
  for (let mask = 0; mask < states; mask++) {
    let pr = 1, hitsTop = 0, g = 0;
    for (let i = 0; i < m; i++) {
      if ((mask >> i) & 1) { pr *= top[i]; hitsTop++; g += w[i]; } else pr *= 1 - top[i];
      gains[i + 1] = g;
    }
    if (pr < 1e-12) continue;
    for (let k = m + 1; k <= 10; k++) gains[k] = g;
    for (let tc = 0; tc < 20; tc++) {
      const pAll = pr * tailD[tc];
      if (pAll < 1e-12) continue;
      const rawTot = hitsTop + tc, tot = Math.min(10, rawTot);
      for (const c of ["quiet", "normal", "viral"] as const) {
        const [lo, hi] = RANGE[c];
        if (rawTot >= lo && (c === "viral" || rawTot <= hi)) {
          zSum[c] += pAll;
          for (let k = 1; k <= 10; k++) {
            const sc = gains[k] / IDCG[Math.max(k, tot)];
            pass[c][k] += pAll * 2 * ((sc >= 0.2 ? 1 : 0) + (sc >= 0.4 ? 1 : 0) + (sc >= 0.6 ? 1 : 0));
          }
        }
      }
    }
  }
  for (const c of ["quiet", "normal", "viral"] as const) {
    if (zSum[c] > 1e-12) for (let k = 1; k <= 10; k++) pass[c][k] /= zSum[c];
    else pass[c][c === "quiet" ? 2 : c === "normal" ? 5 : 10] = 3.0;
  }
  return pass;
}

export function fitBayesPolicy(
  rows: { kind: Kind; E: number; Y: number; M: number }[], sigma: number, temp = 2, extraMean = 0.35,
): BayesPolicy {
  const mu: Record<string, [number, number, number]> = {};
  const sd = [0, 0, 0], cnt = [0, 0, 0];
  for (const c of ALL_KINDS) {
    const r = rows.filter((t) => t.kind === c);
    const vec = ([0, 1, 2] as const).map((j) => {
      const k = j === 0 ? "E" : j === 1 ? "Y" : "M";
      const v = r.map((x) => x[k]).filter(Number.isFinite);
      return v.length ? r5(v.reduce((a, b) => a + b, 0) / v.length) : 0;
    }) as [number, number, number];
    mu[c] = vec;
    for (const x of r) {
      const vals = [x.E, x.Y, x.M];
      for (let j = 0; j < 3; j++) if (Number.isFinite(vals[j])) { sd[j] += (vals[j] - vec[j]) ** 2; cnt[j]++; }
    }
  }
  const sds = ([0, 1, 2] as const).map((j) => r5(Math.max(SD_MIN[j], Math.sqrt(sd[j] / Math.max(1, cnt[j] - 4)) || 1))) as [number, number, number];
  return { mu: mu as Record<Kind, [number, number, number]>, sds, sigma: r5(sigma), temp, extraMean };
}

export function decideBayes(E: number, Y: number, games: Game[], preds: number[], pol: BayesPolicy): { type: Kind; k: number } {
  const ms: number[] = [];
  games.forEach((g, i) => { if (Number(g.visits) < 25000) ms.push(margin(preds[i], Number(g.visits) || 0)); });
  ms.sort((a, b) => b - a);
  if (!ms.length) return { type: "none", k: 0 };
  const vec = [E, Y, ms[0]];
  const nFin = vec.filter(Number.isFinite).length;
  const ll: Record<string, number> = {};
  for (const c of ALL_KINDS) {
    let s = 0;
    for (let j = 0; j < 3; j++) if (Number.isFinite(vec[j])) s -= 0.5 * ((vec[j] - pol.mu[c][j]) / pol.sds[j]) ** 2;
    ll[c] = s / pol.temp;
  }
  const mx = Math.max(...ALL_KINDS.map((c) => ll[c]));
  const w = ALL_KINDS.map((c) => PRIOR[c] * Math.exp(ll[c] - mx));
  const z = w.reduce((a, b) => a + b, 0);
  const P: Record<string, number> = {};
  ALL_KINDS.forEach((c, i) => (P[c] = w[i] / z));
  const ce = condExp(ms.map((m) => Phi(m / pol.sigma)), pol.extraMean);
  // Require at least 2 finite signals before allowing the none gate (protects tiny snapshots like ex1).
  let bestK = nFin >= 2 ? 0 : 1;
  let bestV = nFin >= 2 ? 5 * P.none : -1;
  for (let k = 1; k <= Math.min(10, ms.length); k++) {
    const v = P.quiet * ce.quiet[k] + P.normal * ce.normal[k] + P.viral * ce.viral[k];
    if (v > bestV + 1e-12) { bestV = v; bestK = k; }
  }
  const topKind = ALL_KINDS.reduce((b, c) => (P[c] > P[b] ? c : b), "quiet" as Kind);
  return { type: bestK === 0 ? "none" : topKind, k: bestK };
}
