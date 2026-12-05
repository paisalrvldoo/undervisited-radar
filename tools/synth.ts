// Seeded synthetic week generator calibrated on the 12 practice snapshots.
// Usage: node tools/synth.ts [nPerKind] [seed]   (prints REAL-CV vs SYN comparison)
import { readFileSync } from "node:fs";
import { loadAll, score } from "./data.ts";
import { loadCache } from "./cvcache.ts";
import { snapshotFeatures, weekSignals, classifyWeek, rankIds, margin, quantile, DEFAULT_POLICY } from "./features.ts";
import type { Game } from "./features.ts";
import { predict } from "./gbm.ts";
import type { Model } from "./gbm.ts";

export type Kind = "quiet" | "normal" | "viral" | "none";
export const KINDS: Kind[] = ["quiet", "normal", "viral", "none"];
export const HIDDEN_MIX: Record<Kind, number> = { quiet: 6, normal: 3, viral: 6, none: 2 };
export type SynthWeek = {
  id: string; kind: Kind; games: Game[]; X: number[][]; y: number[]; breakouts: string[];
};

type KindCfg = {
  driftMu: number; driftSd: number; growMu: number; growSd: number;
  growDur: number; growShare: number; range: [number, number];
};

const CFG: Record<Kind, KindCfg> = {
  none:   { driftMu: -0.0240, driftSd: 0.0025, growMu: 0.048, growSd: 0.015, growDur: 3.5, growShare: 0.105, range: [0, 0] },
  quiet:  { driftMu: -0.0095, driftSd: 0.0032, growMu: 0.086, growSd: 0.024, growDur: 6.2, growShare: 0.115, range: [2, 4] },
  normal: { driftMu:  0.0005, driftSd: 0.0025, growMu: 0.120, growSd: 0.032, growDur: 7.0, growShare: 0.125, range: [4, 8] },
  viral:  { driftMu:  0.0255, driftSd: 0.0025, growMu: 0.155, growSd: 0.040, growDur: 8.8, growShare: 0.145, range: [11, 18] },
};

export function makeRng(seed: number) {
  let s = seed >>> 0;
  const u = (): number => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const n = (): number => Math.sqrt(-2 * Math.log(Math.max(1e-12, u()))) * Math.cos(2 * Math.PI * u());
  const int = (lo: number, hi: number): number => lo + Math.floor(u() * (hi - lo + 1));
  const unif = (lo: number, hi: number): number => lo + u() * (hi - lo);
  return { u, n, int, unif };
}
type Rng = ReturnType<typeof makeRng>;

const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));
const driftFut = (drift: number, t: number) => drift * 10 * (1 - Math.exp(-t / 10));

function drawStay(r: Rng, zShift = 0) {
  const z = r.n() + zShift;
  const favRate = clamp(Math.exp(-3.175 + 0.51 * z + 0.34 * r.n()), 0.002, 0.45);
  const sess = Math.round(clamp(Math.exp(2.460 + 0.51 * z + 0.34 * r.n()), 1.0, 60.0) * 10) / 10;
  return { z, favRate, sess };
}

function simGame(idx: number, cfg: KindCfg, drift: number, r: Rng): { g: Game; f30: number } {
  const p = r.u(), noise = () => Math.exp(0.20 * r.n());
  let age = 1, dv = new Array<number>(14).fill(0), f30 = 0, visits = 0;
  let stay = drawStay(r);
  const growR = () => Math.max(0.015, cfg.growMu + cfg.growSd * r.n());
  const durOf = (z: number) => clamp(cfg.growDur + 3.2 * z + 3.6 * r.n(), 0, 26);
  const c1 = 0.088, c2 = c1 + cfg.growShare, c3 = c2 + 0.120, c4 = c3 + 0.095, c5 = c4 + 0.032, c6 = 0.695;

  if (p < c1) { // new launch: age 1..4
    age = r.int(1, 4);
    const sub = r.u();
    stay = drawStay(r, sub < 0.32 ? 0.45 : sub < 0.84 ? -0.35 : 0);
    const base = Math.exp(5.65 + 0.98 * r.n());
    const rate = sub < 0.32 ? growR() : sub < 0.84 ? r.unif(-0.14, -0.04) : r.n() * 0.015;
    const D = sub < 0.32 ? durOf(stay.z) : sub < 0.84 ? r.unif(8, 18) : 0;
    for (let k = 0; k < age; k++) dv[14 - age + k] = Math.max(1, Math.round(base * Math.exp((rate + drift) * (k - age + 1)) * noise()));
    const shock = Math.exp(0.14 * r.n());
    for (let t = 1; t <= 30; t++) {
      const eff = sub < 0.32 ? rate * Math.min(t, D) - 0.012 * Math.max(0, t - D)
        : sub < 0.84 ? rate * Math.min(t, D) : rate * Math.min(t, 15);
      f30 += Math.max(1, Math.round(base * shock * Math.exp(eff + driftFut(drift, t)) * noise()));
    }
    visits = dv.reduce((a, b) => a + b, 0);
  } else if (p < c2) { // steady grower: age 5..45
    age = r.int(5, 45);
    const base = Math.exp(5.68 + 1.15 * r.n()), rate = growR(), D = durOf(stay.z), act = Math.min(14, age);
    for (let k = 0; k < act; k++) dv[14 - act + k] = Math.max(1, Math.round(base * Math.exp((rate + drift) * (k - act + 1)) * noise()));
    const shock = Math.exp(0.12 * r.n());
    for (let t = 1; t <= 30; t++) {
      f30 += Math.max(1, Math.round(base * shock * Math.exp(rate * Math.min(t, D) - 0.012 * Math.max(0, t - D) + driftFut(drift, t)) * noise()));
    }
    const sum14 = dv.reduce((a, b) => a + b, 0);
    visits = age <= 14 ? sum14 : Math.round(sum14 * (1 + Math.exp(-1.2 + 0.6 * r.n()) * Math.min(1, (age - 14) / 20)));
  } else if (p < c3) { // post-launch fader: age 5..30
    age = r.int(5, 30);
    const base = Math.exp(4.95 + 1.0 * r.n()), rate = -r.unif(0.045, 0.095), D = r.unif(8, 16), act = Math.min(14, age);
    for (let k = 0; k < act; k++) dv[14 - act + k] = Math.max(1, Math.round(base * Math.exp((rate + drift) * (k - act + 1)) * noise()));
    const shock = Math.exp(0.16 * r.n());
    for (let t = 1; t <= 30; t++) f30 += Math.max(1, Math.round(base * shock * Math.exp(rate * Math.min(t, D) + driftFut(drift, t)) * noise()));
    const sum14 = dv.reduce((a, b) => a + b, 0);
    visits = age <= 14 ? sum14 : Math.round(sum14 + (age - 14) * dv[0] * Math.exp(r.unif(0.1, 0.6)));
  } else if (p < c4) { // 1-day spike that fades: age 14..200
    age = r.int(14, 200);
    const base = Math.exp(4.9 + 0.85 * r.n()), peak = r.int(6, 13);
    const mult = Math.exp(r.unif(2.2, 3.7)), dec = r.unif(0.45, 0.90), r0 = r.n() * 0.008;
    for (let i = 0; i < 14; i++) {
      const b = base * Math.exp((r0 + drift) * (i - 13));
      const sp = i >= peak ? base * (mult - 1) * Math.exp(-dec * (i - peak)) : 0;
      dv[i] = Math.max(1, Math.round((b + sp) * noise()));
    }
    const shock = Math.exp(0.22 * r.n());
    for (let t = 1; t <= 30; t++) {
      const b = base * shock * Math.exp(r0 * Math.min(t, 12) + driftFut(drift, t));
      const sp = base * (mult - 1) * Math.exp(-dec * (13 - peak + t));
      f30 += Math.max(1, Math.round((b + sp) * noise()));
    }
    const sum14 = dv.reduce((a, b) => a + b, 0);
    visits = age === 14 ? sum14 : Math.round(sum14 + (age - 14) * base * Math.exp(0.25 * r.n()));
  } else if (p < c5) { // sleeper: flat at snapshot, starts rising in next 30 days
    age = r.int(14, 120);
    const base = Math.exp(5.3 + 0.95 * r.n()), r0 = r.n() * 0.009, t0 = r.int(1, 16);
    const rate = growR() * 1.1, D = durOf(stay.z) + 4;
    for (let i = 0; i < 14; i++) dv[i] = Math.max(1, Math.round(base * Math.exp((r0 + drift) * (i - 13)) * noise()));
    for (let t = 1; t <= 30; t++) {
      const g = t >= t0 ? rate * Math.min(t - t0 + 1, D) : 0;
      f30 += Math.max(1, Math.round(base * Math.exp(g + driftFut(drift, t)) * noise()));
    }
    const sum14 = dv.reduce((a, b) => a + b, 0);
    visits = age === 14 ? sum14 : Math.round(sum14 + (age - 14) * base * Math.exp(-0.1 + 0.25 * r.n()));
  } else if (p < c6) { // flat eligible: age 5..500, visits < 25000
    age = r.u() < 0.06 ? r.int(5, 13) : r.int(14, 500);
    const targetV = Math.exp(r.unif(Math.log(350), Math.log(24200)));
    const base = Math.max(2, (targetV / age) * Math.exp(0.1 + 0.25 * r.n())), r0 = -0.002 + 0.009 * r.n();
    const act = Math.min(14, age);
    for (let k = 0; k < act; k++) dv[14 - act + k] = Math.max(1, Math.round(base * Math.exp((r0 + drift) * (k - act + 1)) * noise()));
    const shock = Math.exp(-0.08 + 0.24 * r.n());
    for (let t = 1; t <= 30; t++) f30 += Math.max(1, Math.round(base * shock * Math.exp(r0 * Math.min(t, 12) + driftFut(drift, t)) * noise()));
    const sum14 = dv.reduce((a, b) => a + b, 0);
    visits = age <= 14 ? Math.min(24990, sum14) : Math.min(24990, Math.max(sum14, Math.round(targetV)));
    if (age <= 14 && sum14 > 24990) visits = sum14;
  } else { // flat established: age 60..1500, visits >= 25000
    age = r.u() < 0.55 ? r.int(60, 500) : r.int(501, 1500);
    const targetV = Math.exp(r.unif(Math.log(25500), Math.log(3500000)));
    const base = Math.max(15, (targetV / age) * Math.exp(0.08 + 0.35 * r.n())), r0 = -0.002 + 0.009 * r.n();
    for (let i = 0; i < 14; i++) dv[i] = Math.max(1, Math.round(base * Math.exp((r0 + drift) * (i - 13)) * noise()));
    const shock = Math.exp(-0.08 + 0.24 * r.n());
    for (let t = 1; t <= 30; t++) f30 += Math.max(1, Math.round(base * shock * Math.exp(r0 * Math.min(t, 12) + driftFut(drift, t)) * noise()));
    const sum14 = dv.reduce((a, b) => a + b, 0);
    visits = Math.max(25000, sum14, Math.round(targetV));
  }

  const favorites = Math.min(visits, Math.max(0, Math.round(visits * stay.favRate)));
  return { g: { id: `g${idx}`, visits, favorites, avg_session_min: stay.sess, days_since_release: age, daily_visits: dv }, f30 };
}

export function generateWeek(kind: Kind, id: string, r: Rng): { week: SynthWeek; tries: number } {
  const cfg = CFG[kind];
  for (let tries = 1; tries <= 500; tries++) {
    const nGames = r.int(245, 340), drift = cfg.driftMu + cfg.driftSd * r.n();
    const games: Game[] = [], f30s: number[] = [], bk: { id: string; tot: number }[] = [];
    for (let i = 0; i < nGames; i++) {
      const { g, f30 } = simGame(i + 1, cfg, drift, r);
      games.push(g); f30s.push(f30);
      if (g.visits < 25000 && g.visits + f30 >= 100000) bk.push({ id: g.id, tot: g.visits + f30 });
    }
    if (bk.length >= cfg.range[0] && bk.length <= cfg.range[1]) {
      bk.sort((a, b) => b.tot - a.tot);
      const { X } = snapshotFeatures(games);
      return { week: { id, kind, games, X, y: f30s.map((v) => Math.log(1 + Math.max(0, v))), breakouts: bk.map((b) => b.id) }, tries };
    }
  }
  throw new Error(`failed to sample ${kind} week in 500 tries`);
}

export function generateMixSuite(mult: number, seed = 20261205): { weeks: SynthWeek[]; meanTries: Record<Kind, number> } {
  const r = makeRng(seed), weeks: SynthWeek[] = [];
  const meanTries: Record<Kind, number> = { quiet: 0, normal: 0, viral: 0, none: 0 };
  for (const kind of KINDS) {
    const cnt = HIDDEN_MIX[kind] * mult;
    let sumT = 0;
    for (let i = 0; i < cnt; i++) { const res = generateWeek(kind, `s_${kind}_${i + 1}`, r); weeks.push(res.week); sumT += res.tries; }
    meanTries[kind] = sumT / cnt;
  }
  return { weeks, meanTries };
}

function summarize(label: string, items: { games: Game[]; y: number[]; breakouts: string[]; preds: number[] }[]) {
  const Es: number[] = [], Ys: number[] = [], M1s: number[] = [], M5s: number[] = [], bks: number[] = [], scs: number[] = [];
  let se = 0, cnt = 0, nl = 0, elig = 0, tot = 0, bars = 0;
  for (const w of items) {
    const { E, Y } = weekSignals(w.games);
    w.preds.forEach((p, i) => { se += (p - w.y[i]) ** 2; cnt++; });
    const ms: number[] = [];
    w.games.forEach((g, i) => {
      tot++; if (g.days_since_release <= 13) nl++; if (g.visits < 25000) { elig++; ms.push(margin(w.preds[i], g.visits)); }
    });
    ms.sort((a, b) => b - a);
    const c = classifyWeek(E, Y, ms[0] ?? -10, DEFAULT_POLICY);
    const sc = score(rankIds(w.games, w.preds, c.k).ids, w.breakouts);
    scs.push(sc);
    bars += w.breakouts.length ? [0.2, 0.4, 0.6].filter((b) => sc >= b - 1e-12).length / 3 : sc === 1 ? 1 : 0;
    Es.push(E); Ys.push(Y); M1s.push(ms[0] ?? -10); M5s.push(ms[4] ?? -10); bks.push(w.breakouts.length);
  }
  const med = (a: number[]) => quantile(a, 0.5);
  const rng = (a: number[]) => `[${quantile(a, 0.1).toFixed(3)},${quantile(a, 0.9).toFixed(3)}]`;
  console.log(
    `${label.padEnd(13)} n=${String(items.length).padStart(3)} bk=${med(bks).toFixed(1).padStart(4)} ` +
    `E=${med(Es).toFixed(4).padStart(7)}${rng(Es)} Y=${med(Ys).toFixed(3)}${rng(Ys)} ` +
    `M1=${med(M1s).toFixed(2).padStart(5)} M5=${med(M5s).toFixed(2).padStart(5)} ` +
    `rmse=${Math.sqrt(se / cnt).toFixed(3)} sc=${med(scs).toFixed(2)} pass=${(100 * bars / items.length).toFixed(0)}% ` +
    `nl=${(100 * nl / tot).toFixed(1)}% el=${(100 * elig / tot).toFixed(1)}%`,
  );
}

if (import.meta.url === new URL(process.argv[1], "file://").href) {
  const nPer = Number(process.argv[2]) || 60, seed = Number(process.argv[3]) || 20261205;
  const raw = JSON.parse(readFileSync(new URL("../model.json", import.meta.url), "utf8"));
  const m: Model = { base: raw.base, trees: raw.trees };
  const real = loadAll(), cache = loadCache(real);
  const realKind = (nb: number): Kind => (nb === 0 ? "none" : nb <= 3 ? "quiet" : nb <= 8 ? "normal" : "viral");
  const r = makeRng(seed);
  console.log("=== REAL (out-of-sample CV) vs SYNTHETIC (full model.json) ===");
  for (const kind of KINDS) {
    const rw = real.map((w, i) => ({ ...w, preds: cache.outer[i] })).filter((w) => realKind(w.breakouts.length) === kind);
    const sw: { games: Game[]; y: number[]; breakouts: string[]; preds: number[] }[] = [];
    let tries = 0;
    for (let i = 0; i < nPer; i++) {
      const { week, tries: tr } = generateWeek(kind, `${kind}${i}`, r);
      sw.push({ ...week, preds: week.X.map((x) => predict(m, x)) });
      tries += tr;
    }
    summarize(`REAL ${kind}`, rw);
    summarize(`SYN  ${kind}`, sw);
    console.log(`  (${kind} avg rejection tries: ${(tries / nPer).toFixed(2)})`);
  }
}
