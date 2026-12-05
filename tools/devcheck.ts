// End-to-end smoke check for main.ts against all 13 public kit examples (ex1 + p01..p12).
// Exercises the shipped v2 3-GBM ensemble and Bayes-conditioned policy stored in model.json
// through main.ts and scores each output with the official kit checker.
// Usage: node tools/devcheck.ts
import { execFileSync, spawnSync } from "node:child_process";
import { mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const kit = process.env.KIT_DIR || "/workspace/radar/kit/examples";
const main = fileURLToPath(new URL("../main.ts", import.meta.url));
const modelPath = fileURLToPath(new URL("../model.json", import.meta.url));

const meta = JSON.parse(readFileSync(modelPath, "utf8"));
const policyMode = meta.bayes ? "bayes" : "legacy-policy";
const out = mkdtempSync(join(tmpdir(), "radar-"));

try {
  const t0 = Date.now();
  execFileSync("node", [main], {
    env: { ...process.env, MAKEFUN_INPUT_DIR: `${kit}/input`, MAKEFUN_OUTPUT_DIR: out },
    stdio: "inherit",
  });
  const elapsed = Date.now() - t0;
  console.log(`model v${meta.v ?? 1} (${meta.trees?.length ?? 0} trees, ${meta.features ?? "?"} features, ${policyMode}); main.ts ran in ${elapsed} ms`);

  let pass = 0, fail = 0;
  for (const f of readdirSync(`${kit}/input`).filter((x) => x.endsWith(".in")).sort()) {
    const id = f.slice(0, -3);
    const r = spawnSync("node", [`${kit}/reference/checker/pack/main.ts`, `${kit}/input/${f}`, `${kit}/reference/${id}.out`, join(out, `${id}.out`)], { encoding: "utf8" });
    const ranked = JSON.parse(readFileSync(join(out, `${id}.out`), "utf8")).ranked;
    const ok = r.status === 0;
    if (ok) pass++; else fail++;
    console.log(`${id.padEnd(4)} ${ok ? "PASS" : "FAIL"}  ${(r.stdout || r.stderr).trim().padEnd(28)} exit=${r.status} picks=${ranked.length}`);
  }
  const n = pass + fail;
  console.log(`TOTAL ${fail === 0 ? "PASS" : "FAIL"}: ${pass}/${n} passed, ${fail} failed`);
  if (fail > 0) process.exitCode = 1;
} finally {
  rmSync(out, { recursive: true, force: true });
}
