// radar-9 value-curve experiment: race curve variants on the same two held-out gates.
// Ship only if a variant improves ALL FOUR numbers vs radar-8 (Huber d0.8, median offsets k=6):
// temporal RMSE 0.9936, temporal blind miss x3.0807, category RMSE 0.9312, category blind x3.7287.
import { readFileSync } from 'node:fs';
import { parseSnapshot } from '../lib/model.ts';

const snap = parseSnapshot(readFileSync(new URL('../../kits/token-radar-01/token-radar-01-kit/input/snapshot.json', import.meta.url), 'utf8'));
type P = (typeof snap.protocols)[number];
const comps = snap.protocols.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0);
const X = (p: P) => Math.log10(p.tvl_usd);
const Y = (p: P) => Math.log10(p.mcap_usd!);
const CAT = (p: P) => p.category ?? 'Uncategorised';
function quantile(sorted: number[], q: number): number {
  const at = (sorted.length - 1) * q;
  const lo = Math.floor(at), hi = Math.ceil(at);
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (at - lo);
}
interface Cfg { delta: number; k: number; hingeAt: number | null; catSlopeK: number | null; offsetKind: 'median' | 'mean' | 'trim' }
interface Fit { a: number; b: number; hinge: number; offsets: Map<string, number>; slopes: Map<string, number> }
function fitCurve(rows: P[], cfg: Cfg): Fit {
  // IRLS Huber for [a, b, hinge]
  let a = 0, b = 1, h = 0;
  const hingeX = (p: P) => (cfg.hingeAt === null ? 0 : Math.max(0, X(p) - cfg.hingeAt));
  for (let iter = 0; iter < 80; iter++) {
    const dim = cfg.hingeAt === null ? 2 : 3;
    const g = new Array(dim).fill(0);
    const H: number[][] = Array.from({ length: dim }, () => new Array(dim).fill(0));
    for (const p of rows) {
      const xs = dim === 2 ? [1, X(p)] : [1, X(p), hingeX(p)];
      const pred = xs[0]! * a + xs[1]! * b + (dim === 3 ? xs[2]! * h : 0);
      const r = Y(p) - pred;
      const w = Math.abs(r) <= cfg.delta ? 1 : cfg.delta / Math.abs(r);
      for (let j = 0; j < dim; j++) { g[j] += w * xs[j]! * Y(p); for (let k2 = 0; k2 < dim; k2++) H[j]![k2] += w * xs[j]! * xs[k2]!; }
    }
    // solve
    const beta = solve(H, g);
    const na = beta[0]!, nb = beta[1]!, nh = dim === 3 ? beta[2]! : 0;
    const moved = Math.abs(na - a) + Math.abs(nb - b) + Math.abs(nh - h);
    a = na; b = nb; h = nh;
    if (moved < 1e-10) break;
  }
  const basePred = (p: P) => a + b * X(p) + h * hingeX(p);
  const res = new Map<string, number[]>();
  for (const p of rows) { const l = res.get(CAT(p)) ?? []; l.push(Y(p) - basePred(p)); res.set(CAT(p), l); }
  const offsets = new Map<string, number>();
  for (const [key, list] of res) {
    const sorted = [...list].sort((x, y) => x - y);
    let center: number;
    if (cfg.offsetKind === 'median') center = quantile(sorted, 0.5);
    else if (cfg.offsetKind === 'mean') center = list.reduce((s, v) => s + v, 0) / list.length;
    else { const t = sorted.slice(Math.floor(sorted.length * 0.1), Math.ceil(sorted.length * 0.9)); center = t.reduce((s, v) => s + v, 0) / Math.max(1, t.length); }
    offsets.set(key, (center * list.length) / (list.length + cfg.k));
  }
  const slopes = new Map<string, number>();
  if (cfg.catSlopeK !== null) {
    const byCat = new Map<string, P[]>();
    for (const p of rows) { const l = byCat.get(CAT(p)) ?? []; l.push(p); byCat.set(CAT(p), l); }
    for (const [key, list] of byCat) {
      if (list.length < 4) { slopes.set(key, 0); continue; }
      let num = 0, den = 0;
      for (const p of list) { const dx = X(p) - 8; num += dx * (Y(p) - basePred(p) - (offsets.get(key) ?? 0)); den += dx * dx; }
      const raw = den > 0 ? num / den : 0;
      slopes.set(key, (raw * list.length) / (list.length + cfg.catSlopeK));
    }
  }
  return { a, b, hinge: h, offsets, slopes };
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
function pred(fit: Fit, cfg: Cfg, p: P): number {
  const hx = cfg.hingeAt === null ? 0 : Math.max(0, X(p) - cfg.hingeAt);
  return fit.a + fit.b * X(p) + fit.hinge * hx + (fit.offsets.get(CAT(p)) ?? 0) + (fit.slopes.get(CAT(p)) ?? 0) * (X(p) - 8);
}
const rmse = (ps: number[], ys: number[]) => Math.sqrt(ps.reduce((s, v, i) => s + (v - ys[i]!) ** 2, 0) / ys.length);
const miss = (ps: number[], ys: number[]) => Math.pow(10, quantile(ps.map((v, i) => Math.abs(v - ys[i]!)).sort((x, y) => x - y), 0.5));

const dated = comps.filter((p) => p.listed_at !== null).sort((x, y) => (x.listed_at! < y.listed_at! ? -1 : 1));
const cut = Math.floor(dated.length * 0.7);
const tTrain = dated.slice(0, cut), tTest = dated.slice(cut);
const cats = new Map<string, P[]>();
for (const p of comps) { const l = cats.get(CAT(p)) ?? []; l.push(p); cats.set(CAT(p), l); }

function evaluate(cfg: Cfg) {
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
  return { tRmse: rmse(tP, tY), tMiss: miss(tP, tY), cRmse: rmse(cP, cY), cMiss: miss(cP, cY) };
}

const R8: Cfg = { delta: 0.8, k: 6, hingeAt: null, catSlopeK: null, offsetKind: 'median' };
const base = evaluate(R8);
console.log(`radar-8 curve: tRMSE ${base.tRmse.toFixed(4)} tMiss x${base.tMiss.toFixed(4)} cRMSE ${base.cRmse.toFixed(4)} cMiss x${base.cMiss.toFixed(4)}`);

const variants: { name: string; cfg: Cfg }[] = [];
for (const delta of [0.4, 0.6, 1.0, 1.345, 2.0]) variants.push({ name: `delta ${delta}`, cfg: { ...R8, delta } });
for (const k of [2, 4, 8, 12, 20]) variants.push({ name: `k ${k}`, cfg: { ...R8, k } });
for (const hingeAt of [7.5, 8, 8.5, 9]) variants.push({ name: `hinge ${hingeAt}`, cfg: { ...R8, hingeAt } });
for (const catSlopeK of [6, 12, 24, 48]) variants.push({ name: `catSlope k${catSlopeK}`, cfg: { ...R8, catSlopeK } });
variants.push({ name: 'mean offsets', cfg: { ...R8, offsetKind: 'mean' } });
variants.push({ name: 'trim offsets', cfg: { ...R8, offsetKind: 'trim' } });
variants.push({ name: 'hinge8 + catSlope24', cfg: { ...R8, hingeAt: 8, catSlopeK: 24 } });
variants.push({ name: 'hinge8.5 + catSlope12', cfg: { ...R8, hingeAt: 8.5, catSlopeK: 12 } });
variants.push({ name: 'delta1.0 + hinge8', cfg: { ...R8, delta: 1.0, hingeAt: 8 } });
variants.push({ name: 'delta0.6 + k4 + hinge8', cfg: { ...R8, delta: 0.6, k: 4, hingeAt: 8 } });

let best: { name: string; cfg: Cfg; ev: ReturnType<typeof evaluate> } | null = null;
for (const v of variants) {
  const ev = evaluate(v.cfg);
  const winsAll = ev.tRmse < base.tRmse && ev.tMiss < base.tMiss && ev.cRmse < base.cRmse && ev.cMiss < base.cMiss;
  const winsRmse = ev.tRmse < base.tRmse && ev.cRmse < base.cRmse;
  console.log(`${winsAll ? 'WIN-ALL' : winsRmse ? 'rmse-only' : '    ---'} ${v.name}: tRMSE ${ev.tRmse.toFixed(4)} tMiss x${ev.tMiss.toFixed(4)} cRMSE ${ev.cRmse.toFixed(4)} cMiss x${ev.cMiss.toFixed(4)}`);
  if (winsAll && (!best || ev.tRmse + ev.cRmse < best.ev.tRmse + best.ev.cRmse)) best = { ...v, ev };
}
console.log(best ? `\nVALUE WINNER: ${best.name} cfg=${JSON.stringify(best.cfg)}` : '\nNO VALUE WINNER: radar-8 curve stands');
