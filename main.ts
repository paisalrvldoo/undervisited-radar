// Undervisited Radar entry: reads /input/<id>.in snapshots, writes /output/<id>.out rankings.
import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { snapshotFeatures, weekSignals, classifyWeek, rankIds, DEFAULT_POLICY } from "./tools/features.ts";
import { predict } from "./tools/gbm.ts";
import type { Model } from "./tools/gbm.ts";
import { decideBayes } from "./tools/policy.ts";

const inDir = process.env.MAKEFUN_INPUT_DIR || "/input";
const outDir = process.env.MAKEFUN_OUTPUT_DIR || "/output";

function loadModel(): any {
  const p = process.env.MAKEFUN_BOT_DIR
    ? join(process.env.MAKEFUN_BOT_DIR, "model.json")
    : fileURLToPath(new URL("./model.json", import.meta.url));
  return JSON.parse(readFileSync(p, "utf8"));
}

function solve(text: string, model: any): string[] {
  const snap = JSON.parse(text.replace(/^\uFEFF/, ""));
  const games = Array.isArray(snap?.games) ? snap.games.filter((g: any) => g && typeof g === "object") : [];
  if (!games.length) return [];
  const m: Model = { base: model.base, trees: model.trees };
  const { X } = snapshotFeatures(games);
  const preds = X.map((x) => predict(m, x));
  const { E, Y } = weekSignals(games);
  const k = model.bayes
    ? decideBayes(E, Y, games, preds, model.bayes).k
    : classifyWeek(E, Y, rankIds(games, preds, 1).top, { ...DEFAULT_POLICY, ...(model.policy || {}) }).k;
  return rankIds(games, preds, Math.min(10, k)).ids;
}

function main(): void {
  try { mkdirSync(outDir, { recursive: true }); } catch {}
  let files: string[] = [];
  try { files = readdirSync(inDir).filter((f) => f.endsWith(".in")).sort(); } catch {}
  let model: any = null;
  try { model = loadModel(); } catch {}
  for (const f of files) {
    let ranked: string[] = [];
    try { if (model) ranked = solve(readFileSync(join(inDir, f), "utf8"), model); } catch { ranked = []; }
    try { writeFileSync(join(outDir, f.slice(0, -3) + ".out"), JSON.stringify({ ranked }) + "\n"); } catch {}
  }
}

try { main(); } catch {}
