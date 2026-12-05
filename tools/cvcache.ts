// Nested leave-one-week-out predictions, cached for honest-CV tooling (tools/honest.ts, tools/robust.ts).
// outer[f]    = predictions for week f from a model trained on the other 11 weeks.
// inner[f][t] = predictions for week t (t != f) from a model trained on the 10 weeks other than f and t.
// Usage: node tools/cvcache.ts            (writes tmp_out/cvcache_v2.json, ~90 s)
import { writeFileSync, readFileSync, existsSync, mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { loadAll } from "./data.ts";
import type { Week } from "./data.ts";
import { FEATURE_NAMES } from "./features.ts";
import { trainEnsemble, predict, ENSEMBLE_SPECS } from "./gbm.ts";

export type CvCache = { params: string; outer: number[][]; inner: (number[] | null)[][] };

const dir = fileURLToPath(new URL("../tmp_out/", import.meta.url));
export const CACHE_PATH = dir + "cvcache_v2.json";
const KEY = JSON.stringify({ f: FEATURE_NAMES.length, specs: ENSEMBLE_SPECS });

function fitPredict(tr: Week[], te: Week): number[] {
  const m = trainEnsemble(tr.flatMap((o) => o.X), tr.flatMap((o) => o.y), ENSEMBLE_SPECS);
  return te.X.map((x) => Number(predict(m, x).toFixed(6)));
}

export function buildCache(weeks: Week[]): CvCache {
  const outer: number[][] = [];
  const inner: (number[] | null)[][] = [];
  for (let f = 0; f < weeks.length; f++) {
    outer.push(fitPredict(weeks.filter((_, i) => i !== f), weeks[f]));
    const row: (number[] | null)[] = [];
    for (let t = 0; t < weeks.length; t++) {
      row.push(t === f ? null : fitPredict(weeks.filter((_, i) => i !== f && i !== t), weeks[t]));
    }
    inner.push(row);
    process.stderr.write(`fold ${weeks[f].id} done\n`);
  }
  return { params: KEY, outer, inner };
}

export function loadCache(weeks: Week[]): CvCache {
  if (existsSync(CACHE_PATH)) {
    const c = JSON.parse(readFileSync(CACHE_PATH, "utf8")) as CvCache;
    if (c.params === KEY && c.outer.length === weeks.length) return c;
  }
  const c = buildCache(weeks);
  mkdirSync(dir, { recursive: true });
  writeFileSync(CACHE_PATH, JSON.stringify(c));
  return c;
}

if (import.meta.url === new URL(process.argv[1], "file://").href) {
  const t0 = Date.now();
  loadCache(loadAll());
  console.log(`cache ready at ${CACHE_PATH} in ${Date.now() - t0} ms`);
}
