// radar-9 value experiment round 2: ensembles + fitted extra terms + finer delta grid.
import { readFileSync } from 'node:fs';
import { parseSnapshot } from '../lib/model.ts';

const snap = parseSnapshot(readFileSync(new URL('../../kits/token-radar-01/token-radar-01-kit/input/snapshot.json', import.meta.url), 'utf8'));
type P = (typeof snap.protocols)[number];
const comps = snap.protocols.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0);
const X = (p: P) => Math.log10(p.tvl_usd);
const Y = (p: P) => Math.log10(p.mcap_usd!);
const CAT = (p: P) => p.category ?? 'Uncategorised';
const ASOF = Date.parse(snap.as_of);
const ageOf = (p: P) => (p.listed_at === null ? null : Math.max(0, Math.floor((ASOF - Date.parse(p.listed_at)) / 86400000)));
function quantile(sorted: number[], q: number): number {
  const at = (sorted.length - 1) * q;
  const lo = Math.floor(at), hi = Math.ceil(at);
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (at - lo);
}
function solve(A: number[][], b: number[]): number[] {
  const n = b.length;
  const m = A.map((row, i) => [...row, b[i]!]);
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(m[r]![c]!) > Math.abs(m[piv]![c]!)) piv = r;
    [m[c], m[piv]] = [m[piv]!, m[c]!];
    const d = m[c]![c]!;
    for (let r = 0; r < n; r++) { if (r === c || d === 0) continue; const f = m[r]![c]! / d; for (let k = c; k <= n; k++) m[r]![k] = m[r]![k]! - f * m[c]![k]!; }
  }
  return m.map((row, i) => row[n]! / (row[i] === 0 ? 1 : row[i]!));
}
type Term = 'age' | 'chains' | 'mom' | 'age2' | 'mom2' | 'x_age' | 'x_mom';
const termX = (t: Term, p: P): number => {
  const age = ageOf(p);
  const la = age === null ? Math.log1p(365) : Math.log1p(age);
  const mom = p.change_7d === null ? 0 : Math.tanh(p.change_7d / 25);
  switch (t) {
    case 'age': return la;
    case 'chains': return Math.min(p.chains.length, 10);
    case 'mom': return mom;
    case 'age2': return la * la;
    case 'mom2': return mom * Math.abs(mom);
    case 'x_age': return (X(p) - 8) * la;
    case 'x_mom': return (X(p) - 8) * mom;
  }
};
interface Cfg { delta: number; k: number; terms: Term[]; ridge: number }
interface Fit { beta: number[]; offsets: Map<string, number> }
function fitCurve(rows: P[], cfg: Cfg): Fit {
  const dim = 2 + cfg.terms.length;
  const xsOf = (p: P) => [1, X(p), ...cfg.terms.map((t) => termX(t, p))];
  let beta = new Array(dim).fill(0); beta[1] = 1;
  for (let iter = 0; iter < 80; iter++) {
    const g = new Array(dim).fill(0);
    const H: number[][] = Array.from({ length: dim }, () => new Array(dim).fill(0));
    for (const p of rows) {
      const xs = xsOf(p);
      const pred = xs.reduce((s, v, j) => s + v * beta[j]!, 0);
      const r = Y(p) - pred;
      const w = Math.abs(r) <= cfg.delta ? 1 : cfg.delta / Math.abs(r);
      for (let j = 0; j < dim; j++) { g[j] += w * xs[j]! * Y(p); for (let k2 = 0; k2 < dim; k2++) H[j]![k2] += w * xs[j]! * xs[k2]!; }
    }
    for (let j = 2; j < dim; j++) H[j]![j] += cfg.ridge;
    const nb = solve(H, g);
    const moved = nb.reduce((s, v, j) => s + Math.abs(v - beta[j]!), 0);
    beta = nb;
    if (moved < 1e-10) break;
  }
  const basePred = (p: P) => xsOf(p).reduce((s, v, j) => s + v * beta[j]!, 0);
  const res = new Map<string, number[]>();
  for (const p of rows) { const l = res.get(CAT(p)) ?? []; l.push(Y(p) - basePred(p)); res.set(CAT(p), l); }
  const offsets = new Map<string, number>();
  for (const [key, list] of res) { const sorted = [...list].sort((x, y) => x - y); offsets.set(key, (quantile(sorted, 0.5) * list.length) / (list.length + cfg.k)); }
  return { beta, offsets };
}
function pred(fit: Fit, cfg: Cfg, p: P): number {
  const xs = [1, X(p), ...cfg.terms.map((t) => termX(t, p))];
  return xs.reduce((s, v, j) => s + v * fit.beta[j]!, 0) + (fit.offsets.get(CAT(p)) ?? 0);
}
const rmse = (ps: number[], ys: number[]) => Math.sqrt(ps.reduce((s, v, i) => s + (v - ys[i]!) ** 2, 0) / ys.length);
const miss = (ps: number[], ys: number[]) => Math.pow(10, quantile(ps.map((v, i) => Math.abs(v - ys[i]!)).sort((x, y) => x - y), 0.5));
const dated = comps.filter((p) => p.listed_at !== null).sort((x, y) => (x.listed_at! < y.listed_at! ? -1 : 1));
const cut = Math.floor(dated.length * 0.7);
const tTrain = dated.slice(0, cut), tTest = dated.slice(cut);
const cats = new Map<string, P[]>();
for (const p of comps) { const l = cats.get(CAT(p)) ?? []; l.push(p); cats.set(CAT(p), l); }
function predsOf(cfg: Cfg): { tP: number[]; tY: number[]; cP: number[]; cY: number[] } {
  const tf = fitCurve(tTrain, cfg);
  const tP = tTest.map((p) => pred(tf, cfg, p));
  const tY = tTest.map(Y);
  const cP: number[] = []; const cY: number[] = [];
  for (const [cat, list] of [...cats.entries()].sort((x, y) => (x[0] < y[0] ? -1 : 1))) {
    if (list.length < 8) continue;
    const train = comps.filter((p) => CAT(p) !== cat);
    const f = fitCurve(train, cfg);
    for (const p of list) { cP.push(pred(f, cfg, p)); cY.push(Y(p)); }
  }
  return { tP, tY, cP, cY };
}
function evOf(pr: { tP: number[]; tY: number[]; cP: number[]; cY: number[] }) {
  return { tRmse: rmse(pr.tP, pr.tY), tMiss: miss(pr.tP, pr.tY), cRmse: rmse(pr.cP, pr.cY), cMiss: miss(pr.cP, pr.cY) };
}
const R8: Cfg = { delta: 0.8, k: 6, terms: [], ridge: 1 };
const basePr = predsOf(R8);
const base = evOf(basePr);
console.log(`radar-8: tRMSE ${base.tRmse.toFixed(4)} tMiss x${base.tMiss.toFixed(4)} cRMSE ${base.cRmse.toFixed(4)} cMiss x${base.cMiss.toFixed(4)}`);

const candidates: { name: string; pr: ReturnType<typeof predsOf> }[] = [];
const add = (name: string, cfg: Cfg) => candidates.push({ name, pr: predsOf(cfg) });
for (const delta of [0.85, 0.95]) add(`delta ${delta}`, { ...R8, delta });
add('delta0.9 k2', { delta: 0.9, k: 2, terms: [], ridge: 1 });
add('delta0.9 k4', { delta: 0.9, k: 4, terms: [], ridge: 1 });
add('delta0.85 k2', { delta: 0.85, k: 2, terms: [], ridge: 1 });
add('delta0.95 k2', { delta: 0.95, k: 2, terms: [], ridge: 1 });
add('delta1.0 k2', { delta: 1.0, k: 2, terms: [], ridge: 1 });
add('delta0.4 k2', { delta: 0.4, k: 2, terms: [], ridge: 1 });
for (const t of ['age', 'chains', 'mom', 'age2', 'mom2', 'x_age', 'x_mom'] as Term[]) add(`term ${t}`, { ...R8, terms: [t], ridge: 3 });
add('terms age+mom', { ...R8, terms: ['age', 'mom'], ridge: 3 });
add('terms age+chains+mom', { ...R8, terms: ['age', 'chains', 'mom'], ridge: 3 });
add('terms all ridge10', { ...R8, terms: ['age', 'chains', 'mom', 'age2', 'mom2', 'x_age', 'x_mom'], ridge: 10 });
// ensembles: average predictions of two configs
const ens = (name: string, a: Cfg, b: Cfg, w = 0.5) => {
  const pa = predsOf(a), pb = predsOf(b);
  candidates.push({ name, pr: { tP: pa.tP.map((v, i) => w * v + (1 - w) * pb.tP[i]!), tY: pa.tY, cP: pa.cP.map((v, i) => w * v + (1 - w) * pb.cP[i]!), cY: pa.cY } });
};
ens('ens d0.4+d1.345', { ...R8, delta: 0.4 }, { ...R8, delta: 1.345 });
ens('ens d0.8+d1.0', R8, { ...R8, delta: 1.0 });
ens('ens d0.4+d0.8', { ...R8, delta: 0.4 }, R8);
ens('ens d0.8+d1.0 w0.7', R8, { ...R8, delta: 1.0 }, 0.7);
ens('ens d0.8+d0.9', R8, { ...R8, delta: 0.9 });
ens('ens d0.85+d0.95', { ...R8, delta: 0.85 }, { ...R8, delta: 0.95 });
ens('ens d0.8+x_mom', R8, { ...R8, terms: ['x_mom'], ridge: 3 });

let best: { name: string; ev: ReturnType<typeof evOf> } | null = null;
for (const c of candidates) {
  const ev = evOf(c.pr);
  const winsAll = ev.tRmse < base.tRmse && ev.tMiss < base.tMiss && ev.cRmse < base.cRmse && ev.cMiss < base.cMiss;
  const winsRmse = ev.tRmse < base.tRmse && ev.cRmse < base.cRmse;
  console.log(`${winsAll ? 'WIN-ALL' : winsRmse ? 'rmse-only' : '    ---'} ${c.name}: tRMSE ${ev.tRmse.toFixed(4)} tMiss x${ev.tMiss.toFixed(4)} cRMSE ${ev.cRmse.toFixed(4)} cMiss x${ev.cMiss.toFixed(4)}`);
  if (winsAll && (!best || ev.tRmse + ev.cRmse < best.ev.tRmse + best.ev.cRmse)) best = { name: c.name, ev };
}
console.log(best ? `\nVALUE WINNER: ${best.name}` : '\nNO VALUE WINNER round 2');
