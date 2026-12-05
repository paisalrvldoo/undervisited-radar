// Loads the practice snapshots with labels, and implements the official score.
import { readFileSync } from "node:fs";
import { snapshotFeatures } from "./features.ts";
import type { Game } from "./features.ts";

export const KIT = process.env.KIT_DIR || "/workspace/radar/kit/examples";
export const WEEKS = ["p01", "p02", "p03", "p04", "p05", "p06", "p07", "p08", "p09", "p10", "p11", "p12"];

export type Week = {
  id: string; games: Game[]; X: number[][]; y: number[]; breakouts: string[]; kind: string;
};

export function kindOf(nb: number): string {
  return nb === 0 ? "none" : nb <= 3 ? "quiet" : nb <= 8 ? (nb === 4 ? "quiet/normal" : "normal") : "viral";
}

export function loadWeek(id: string): Week {
  const snap = JSON.parse(readFileSync(`${KIT}/input/${id}.in`, "utf8"));
  const ref = JSON.parse(readFileSync(`${KIT}/reference/${id}.out`, "utf8"));
  const games: Game[] = snap.games;
  const { X } = snapshotFeatures(games);
  const y = games.map((g) => Math.log(1 + Math.max(0, ref.outcomes[g.id] - g.visits)));
  const breakouts: string[] = ref.breakouts;
  return { id, games, X, y, breakouts, kind: kindOf(breakouts.length) };
}

export function loadAll(): Week[] {
  return WEEKS.map(loadWeek);
}

// Official score from RULES "The score".
export function score(picks: string[], breakouts: string[]): number {
  const T = new Set(breakouts);
  if (T.size === 0) return picks.length === 0 ? 1 : 0;
  let got = 0;
  picks.forEach((id, i) => { if (T.has(id)) got += 1 / Math.log2(i + 2); });
  const m = Math.max(picks.length, Math.min(T.size, 10));
  let den = 0;
  for (let i = 1; i <= m; i++) den += 1 / Math.log2(i + 1);
  return got / den;
}
