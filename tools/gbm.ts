// Gradient boosted regression trees (squared loss), best-first growth,
// quantile-binned split candidates. No dependencies.

export type Tree = number | [number, number, Tree, Tree];
export type Model = { base: number; trees: Tree[] };
export type GbmParams = {
  nTrees: number; lr: number; maxLeaves: number; minLeaf: number; bins: number;
};

// Tuned by LOSO CV (tools/eval.ts): 200 trees x 12 leaves beat the 100 x 8 recipe (93.3 vs 83.3 est.).
export const DEFAULT_PARAMS: GbmParams = { nTrees: 200, lr: 0.1, maxLeaves: 12, minLeaf: 30, bins: 64 };

const r5 = (x: number): number => Number(x.toPrecision(5));

export function predictTree(t: Tree, x: number[]): number {
  while (typeof t !== "number") t = x[t[0]] <= t[1] ? t[2] : t[3];
  return t;
}

export function predict(m: Model, x: number[]): number {
  let s = m.base;
  for (const t of m.trees) s += predictTree(t, x);
  return s;
}

function makeCuts(vals: number[], nb: number): number[] {
  const s = [...vals].sort((a, b) => a - b);
  const u: number[] = [];
  for (const v of s) if (!u.length || v !== u[u.length - 1]) u.push(v);
  const cuts: number[] = [];
  if (u.length <= nb) {
    for (let i = 0; i + 1 < u.length; i++) cuts.push(r5((u[i] + u[i + 1]) / 2));
  } else {
    for (let b = 1; b < nb; b++) {
      const i = Math.floor((b * s.length) / nb);
      if (i <= 0 || i >= s.length || s[i - 1] === s[i]) continue;
      cuts.push(r5((s[i - 1] + s[i]) / 2));
    }
  }
  return [...new Set(cuts)].sort((a, b) => a - b);
}

function binOf(cuts: number[], x: number): number {
  let lo = 0, hi = cuts.length; // first index with x <= cuts[idx]
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (x <= cuts[mid]) hi = mid; else lo = mid + 1;
  }
  return lo;
}

type Split = { gain: number; f: number; b: number };
type Leaf = { rows: Int32Array; sum: number; split: Split | null; set: (t: Tree) => void };

export function train(X: number[][], y: number[], p: GbmParams = DEFAULT_PARAMS): Model {
  const n = X.length, nf = X[0].length;
  const cuts: number[][] = [];
  const bins: Uint8Array[] = [];
  for (let j = 0; j < nf; j++) {
    const c = makeCuts(X.map((r) => r[j]), p.bins);
    cuts.push(c);
    const b = new Uint8Array(n);
    for (let i = 0; i < n; i++) b[i] = binOf(c, X[i][j]);
    bins.push(b);
  }
  let base = 0;
  for (const v of y) base += v;
  base = r5(base / n);
  const pred = new Float64Array(n).fill(base);
  const res = new Float64Array(n);
  const trees: Tree[] = [];
  const hs = new Float64Array(256), hc = new Int32Array(256);

  const bestSplit = (rows: Int32Array, sum: number): Split | null => {
    const cnt = rows.length;
    if (cnt < 2 * p.minLeaf) return null;
    const parent = (sum * sum) / cnt;
    let best: Split | null = null;
    for (let j = 0; j < nf; j++) {
      const nb = cuts[j].length + 1;
      if (nb < 2) continue;
      hs.fill(0, 0, nb); hc.fill(0, 0, nb);
      const bj = bins[j];
      for (let k = 0; k < cnt; k++) { const r = rows[k]; hs[bj[r]] += res[r]; hc[bj[r]]++; }
      let sl = 0, cl = 0;
      for (let b = 0; b < nb - 1; b++) {
        sl += hs[b]; cl += hc[b];
        const cr = cnt - cl;
        if (cl < p.minLeaf) continue;
        if (cr < p.minLeaf) break;
        const sr = sum - sl;
        const gain = (sl * sl) / cl + (sr * sr) / cr - parent;
        if (gain > 1e-9 && (!best || gain > best.gain)) best = { gain, f: j, b };
      }
    }
    return best;
  };

  for (let t = 0; t < p.nTrees; t++) {
    for (let i = 0; i < n; i++) res[i] = y[i] - pred[i];
    let root: Tree = 0;
    const all = new Int32Array(n);
    let s0 = 0;
    for (let i = 0; i < n; i++) { all[i] = i; s0 += res[i]; }
    const leaves: Leaf[] = [{ rows: all, sum: s0, split: null, set: (v) => { root = v; } }];
    leaves[0].split = bestSplit(all, s0);
    while (leaves.length < p.maxLeaves) {
      let bi = -1;
      for (let i = 0; i < leaves.length; i++) {
        const sp = leaves[i].split;
        if (sp && (bi < 0 || sp.gain > (leaves[bi].split as Split).gain)) bi = i;
      }
      if (bi < 0) break;
      const lf = leaves[bi];
      const sp = lf.split as Split;
      const L: number[] = [], R: number[] = [];
      let sl = 0, sr = 0;
      for (const r of lf.rows) {
        if (bins[sp.f][r] <= sp.b) { L.push(r); sl += res[r]; } else { R.push(r); sr += res[r]; }
      }
      const node: [number, number, Tree, Tree] = [sp.f, cuts[sp.f][sp.b], 0, 0];
      lf.set(node);
      const lr = Int32Array.from(L), rr = Int32Array.from(R);
      const left: Leaf = { rows: lr, sum: sl, split: bestSplit(lr, sl), set: (v) => { node[2] = v; } };
      const right: Leaf = { rows: rr, sum: sr, split: bestSplit(rr, sr), set: (v) => { node[3] = v; } };
      leaves.splice(bi, 1, left, right);
    }
    for (const lf of leaves) lf.set(r5((p.lr * lf.sum) / lf.rows.length));
    trees.push(root);
    for (let i = 0; i < n; i++) pred[i] += predictTree(root, X[i]);
  }
  return { base, trees };
}
