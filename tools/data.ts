// Shared practice-week loader and official NDCG scorer for the v2 26-feature 3-GBM ensemble
// and Bayes-conditioned policy tooling (train.ts, cvcache.ts, robust.ts, synth.ts, eval.ts, honest.ts).
// Plain TypeScript with erasable types only (zero dependencies; runs under Node 22+).
import { readFileSync } from "node:fs";
import { snapshotFeatures } from "./features.ts";
import type { Game } from "./features.ts";

/** Root directory of the public practice kit examples (override via KIT_DIR). */
export const KIT = process.env.KIT_DIR || "/workspace/radar/kit/examples";

/** Ordered IDs of the 12 labeled practice weeks (p01-p03 quiet, p04-p06 normal, p07-p09 viral, p10-p12 none). */
export const WEEKS = ["p01", "p02", "p03", "p04", "p05", "p06", "p07", "p08", "p09", "p10", "p11", "p12"];

/** Four-class week regime label used by the v2 Bayes policy (tools/policy.ts) and evaluation harnesses. */
export type WeekKind = "none" | "quiet" | "normal" | "viral";

/** Loaded practice snapshot with v2 26-feature matrix X, log-future-visit targets y, and breakout IDs. */
export type Week = {
  id: string;
  games: Game[];
  X: number[][];
  y: number[];
  breakouts: string[];
  kind: string;
};

/**
 * Coarse display label for a week's breakout count.
 * Tags nb === 4 as "quiet/normal" for readable tables; use kind4() for the strict 4-class v2 taxonomy.
 */
export function kindOf(nb: number): string {
  return nb === 0 ? "none" : nb <= 3 ? "quiet" : nb <= 8 ? (nb === 4 ? "quiet/normal" : "normal") : "viral";
}

/** Maps a breakout count into the strict 4-class v2 week taxonomy used by tools/policy.ts and CV harnesses. */
export function kind4(nb: number): WeekKind {
  return nb === 0 ? "none" : nb <= 3 ? "quiet" : nb <= 8 ? "normal" : "viral";
}

/** Loads snapshot `<id>.in` and reference `<id>.out`, building v2 features X and targets y = ln(1 + future30). */
export function loadWeek(id: string): Week {
  const snap = JSON.parse(readFileSync(`${KIT}/input/${id}.in`, "utf8"));
  const ref = JSON.parse(readFileSync(`${KIT}/reference/${id}.out`, "utf8"));
  const games: Game[] = snap.games;
  const { X } = snapshotFeatures(games);
  const y = games.map((g) => Math.log(1 + Math.max(0, ref.outcomes[g.id] - g.visits)));
  const breakouts: string[] = ref.breakouts;
  return { id, games, X, y, breakouts, kind: kindOf(breakouts.length) };
}

/** Loads all 12 labeled practice weeks (p01..p12) in canonical order. */
export function loadAll(): Week[] {
  return WEEKS.map(loadWeek);
}

/**
 * Official Undervisited Radar NDCG@m score from the competition rules.
 * On none-weeks (|T| === 0), returns 1 iff picks is empty, else 0.
 * Otherwise divides DCG of hits in `picks` by IDCG of m = max(|picks|, min(|T|, 10)).
 */
export function score(picks: string[], breakouts: string[]): number {
  const T = new Set(breakouts);
  if (T.size === 0) return picks.length === 0 ? 1 : 0;
  let got = 0;
  picks.forEach((id, i) => {
    if (T.has(id)) got += 1 / Math.log2(i + 2);
  });
  const m = Math.max(picks.length, Math.min(T.size, 10));
  let den = 0;
  for (let i = 1; i <= m; i++) den += 1 / Math.log2(i + 1);
  return got / den;
}
