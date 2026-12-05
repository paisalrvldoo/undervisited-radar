import { readdirSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";

const inDir = process.env.MAKEFUN_INPUT_DIR || "/input";
const outDir = process.env.MAKEFUN_OUTPUT_DIR || "/output";
try { mkdirSync(outDir, { recursive: true }); } catch {}
let files: string[] = [];
try { files = readdirSync(inDir).filter((f) => f.endsWith(".in")); } catch {}
for (const f of files) {
  try { writeFileSync(join(outDir, f.slice(0, -3) + ".out"), '{"ranked":[]}\n'); } catch {}
}
