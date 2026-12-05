// Trains the GBM on all 12 practice snapshots and writes model.json (one line).
// Usage: node tools/train.ts [nTrees] [maxLeaves]
import { writeFileSync } from "node:fs";
import { loadAll } from "./data.ts";
import { train, DEFAULT_PARAMS } from "./gbm.ts";
import { DEFAULT_POLICY, FEATURE_NAMES } from "./features.ts";

const params = { ...DEFAULT_PARAMS };
if (process.argv[2]) params.nTrees = Number(process.argv[2]);
if (process.argv[3]) params.maxLeaves = Number(process.argv[3]);

const weeks = loadAll();
const X = weeks.flatMap((w) => w.X);
const y = weeks.flatMap((w) => w.y);
const t0 = Date.now();
const model = train(X, y, params);
const out = { v: 1, features: FEATURE_NAMES.length, policy: DEFAULT_POLICY, base: model.base, trees: model.trees };
const json = JSON.stringify(out);
writeFileSync(new URL("../model.json", import.meta.url), json + "\n");
console.log(`trained on ${X.length} rows in ${Date.now() - t0} ms, params ${JSON.stringify(params)}, model.json ${json.length} bytes`);
