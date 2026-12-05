// Feature extraction and week-level signals shared by main.ts, train.ts and eval.ts.
// Plain TypeScript with erasable types only (runs under Node 22 type stripping).

export const FEATURE_NAMES = [
  "ln_last", "ln_m3", "ln_m7", "slope7", "slope14", "spike", "ln_age",
  "age_le14", "age_le2", "fav_rate", "ln_fav_rate", "session", "ln_session",
  "ln_visits", "r2_7", "accel", "drift", "slope7_minus_drift",
];

const ln = Math.log;
const fin = (x: number, d = 0): number => (Number.isFinite(x) ? x : d);

function mean(a: number[]): number {
  if (!a.length) return 0;
  let s = 0;
  for (const v of a) s += v;
  return s / a.length;
}

export function median(a: number[]): number {
  if (!a.length) return NaN;
  const s = [...a].sort((x, y) => x - y);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

export function quantile(a: number[], q: number): number {
  if (!a.length) return NaN;
  const s = [...a].sort((x, y) => x - y);
  const p = (s.length - 1) * q;
  const lo = Math.floor(p);
  const hi = Math.ceil(p);
  return s[lo] + (s[hi] - s[lo]) * (p - lo);
}

// OLS fit of y against 0..n-1: returns slope and R^2.
export function olsFit(y: number[]): { slope: number; r2: number } {
  const n = y.length;
  if (n < 2) return { slope: 0, r2: 0 };
  const mx = (n - 1) / 2;
  const my = mean(y);
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < n; i++) {
    const dx = i - mx, dy = y[i] - my;
    sxy += dx * dy; sxx += dx * dx; syy += dy * dy;
  }
  const slope = sxy / sxx;
  const r2 = syy > 1e-12 ? (sxy * sxy) / (sxx * syy) : 0;
  return { slope: fin(slope), r2: fin(r2) };
}

export type Game = {
  id: string; visits: number; favorites: number; avg_session_min: number;
  days_since_release: number; daily_visits: number[];
};

function cleanDaily(g: Game): number[] {
  const d = Array.isArray(g.daily_visits) ? g.daily_visits : [];
  return d.map((v) => Math.max(0, Number(v) || 0));
}

function num(x: unknown, d: number): number {
  const v = Number(x);
  return Number.isFinite(v) ? v : d;
}

// Week drift: median ln(sum last 7 / sum first 7) over established games.
export function weekDrift(games: Game[]): number {
  const vals: number[] = [];
  for (const g of games) {
    if (num(g.visits, 0) < 25000 || num(g.days_since_release, 0) <= 60) continue;
    const d = cleanDaily(g);
    if (d.length < 2) continue;
    const k = Math.min(7, d.length);
    let a = 0, b = 0;
    for (let i = 0; i < k; i++) { a += d[i]; b += d[d.length - k + i]; }
    if (a > 0 && b > 0) vals.push(ln(b / a));
  }
  return vals.length ? median(vals) : 0;
}

export function gameFeatures(g: Game, drift: number): number[] {
  const d = cleanDaily(g);
  const n = d.length;
  const age = Math.max(1, num(g.days_since_release, 1));
  const active = Math.max(1, Math.min(n, age, 14));
  const act = n ? d.slice(n - active) : [0];
  const lastK = (k: number) => act.slice(Math.max(0, act.length - k));
  const last = act[act.length - 1];
  const m3 = mean(lastK(3));
  const m7 = mean(lastK(7));
  const logs = act.map((v) => ln(1 + v));
  const f7 = olsFit(logs.slice(Math.max(0, logs.length - 7)));
  const f14 = olsFit(logs.slice(Math.max(0, logs.length - 14)));
  const mx = Math.max(...act);
  // days -7..-4 (indices n-7..n-4), restricted to active days
  const prev: number[] = [];
  for (let i = act.length - 7; i <= act.length - 4; i++) if (i >= 0) prev.push(act[i]);
  const visits = Math.max(0, num(g.visits, 0));
  const fav = Math.max(0, num(g.favorites, 0));
  const favRate = visits > 0 ? Math.min(1, fav / visits) : 0;
  const sess = Math.max(0, num(g.avg_session_min, 0));
  return [
    ln(1 + last), ln(1 + m3), ln(1 + m7), f7.slope, f14.slope,
    ln((mx + 1) / (m3 + 1)), ln(age), age <= 14 ? 1 : 0, age <= 2 ? 1 : 0,
    favRate, ln(favRate + 0.001), sess, ln(sess + 0.1), ln(1 + visits), f7.r2,
    ln((m3 + 1) / (mean(prev) + 1)), drift, f7.slope - drift,
  ].map((v) => fin(v));
}

export function snapshotFeatures(games: Game[]): { drift: number; X: number[][] } {
  const drift = weekDrift(games);
  return { drift, X: games.map((g) => gameFeatures(g, drift)) };
}

// Week signals E (established 14-day log slope median) and Y (p90 slope of young games).
// A signal backed by too few games is NaN, so it casts no vote in classifyWeek.
export function weekSignals(games: Game[]): { E: number; Y: number; nE: number; nY: number } {
  const est: number[] = [], young: number[] = [];
  for (const g of games) {
    const d = cleanDaily(g);
    if (d.length < 2 || !d.every((v) => v > 0)) continue;
    const s = olsFit(d.map((v) => ln(v))).slope;
    const age = num(g.days_since_release, 0);
    const vis = num(g.visits, 0);
    if (vis >= 25000 && age > 60) est.push(s);
    if (age >= 15 && age <= 60) young.push(s);
  }
  return {
    E: est.length >= 3 ? median(est) : NaN,
    Y: young.length >= 5 ? quantile(young, 0.9) : NaN,
    nE: est.length, nY: young.length,
  };
}

export type Policy = {
  eNone: number; yNone: number; mNone: number; eViral: number; eQuiet: number;
  kViral: number; kNormal: number; kQuiet: number;
};

export const DEFAULT_POLICY: Policy = {
  eNone: -0.016, yNone: 0.075, mNone: -0.44, eViral: 0.015, eQuiet: -0.001,
  kViral: 10, kNormal: 5, kQuiet: 2,
};

export function classifyWeek(E: number, Y: number, M: number, p: Policy): { type: string; k: number } {
  const votes = (E < p.eNone ? 1 : 0) + (Y < p.yNone ? 1 : 0) + (M < p.mNone ? 1 : 0);
  if (votes >= 2) return { type: "none", k: 0 };
  if (E > p.eViral) return { type: "viral", k: p.kViral };
  if (E < p.eQuiet) return { type: "quiet", k: p.kQuiet };
  return { type: "normal", k: p.kNormal };
}

// Margin of predicted ln(1+future30) over what is needed to reach 100k.
export function margin(pred: number, visits: number): number {
  return pred - ln(1 + Math.max(0, 100000 - visits));
}

// Pick ids: eligible games sorted by margin desc (ties by id), top k.
export function rankIds(games: Game[], preds: number[], k: number): { ids: string[]; top: number } {
  const c: { id: string; m: number }[] = [];
  const seen = new Set<string>();
  games.forEach((g, i) => {
    const id = typeof g.id === "string" ? g.id : "";
    if (!id || seen.has(id) || !(num(g.visits, 1e9) < 25000)) return;
    seen.add(id);
    c.push({ id, m: fin(margin(preds[i], num(g.visits, 0)), -1e9) });
  });
  c.sort((a, b) => b.m - a.m || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  return { ids: c.slice(0, Math.max(0, k)).map((x) => x.id), top: c.length ? c[0].m : -1e9 };
}
