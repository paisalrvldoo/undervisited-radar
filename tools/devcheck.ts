// Runs main.ts on the 13 public examples and the kit checker on each; prints a table.
// Usage: node tools/devcheck.ts
import { execFileSync, spawnSync } from "node:child_process";
import { mkdtempSync, readdirSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const kit = process.env.KIT_DIR || "/workspace/radar/kit/examples";
const main = fileURLToPath(new URL("../main.ts", import.meta.url));
const out = mkdtempSync(join(tmpdir(), "radar-"));
const t0 = Date.now();
execFileSync("node", [main], { env: { ...process.env, MAKEFUN_INPUT_DIR: `${kit}/input`, MAKEFUN_OUTPUT_DIR: out }, stdio: "inherit" });
console.log(`main.ts ran on all inputs in ${Date.now() - t0} ms, output ${out}`);
let pass = 0, n = 0;
for (const f of readdirSync(`${kit}/input`).filter((x) => x.endsWith(".in")).sort()) {
  const id = f.slice(0, -3);
  const r = spawnSync("node", [`${kit}/reference/checker/pack/main.ts`, `${kit}/input/${f}`, `${kit}/reference/${id}.out`, join(out, `${id}.out`)], { encoding: "utf8" });
  const ranked = JSON.parse(readFileSync(join(out, `${id}.out`), "utf8")).ranked;
  n++;
  if (r.status === 0) pass++;
  console.log(`${id.padEnd(4)} ${(r.stdout || r.stderr).trim().padEnd(28)} exit=${r.status} picks=${ranked.length}`);
}
console.log(`checker passes ${pass}/${n}`);
