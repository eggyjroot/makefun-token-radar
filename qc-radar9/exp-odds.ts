// radar-9 odds experiment: beam from radar-8 shipped set, pass = beats radar-8 on both
// gates (passesGates rule) AND 5-fold CV guard vs radar-8 AND bootstrap AUC-diff median > 0.
import { readFileSync } from 'node:fs';
import { parseSnapshot, oddsUniverse, fitOdds, predictOdds, gateMetrics } from '../lib/model.ts';

const snap = parseSnapshot(readFileSync(new URL('../../kits/token-radar-01/token-radar-01-kit/input/snapshot.json', import.meta.url), 'utf8'));
const { rows } = oddsUniverse(snap);

function slugHash(slug: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < slug.length; i++) { h ^= slug.charCodeAt(i); h = Math.imul(h, 0x01000193); }
  return (h >>> 0) % 5;
}
function temporalSplit(rs: typeof rows) {
  const dated = rs.filter((r) => r.p.listed_at !== null).sort((a, b) => (a.p.listed_at! < b.p.listed_at! ? -1 : a.p.listed_at! > b.p.listed_at! ? 1 : a.p.slug < b.p.slug ? -1 : 1));
  const cut = Math.floor(dated.length * 0.7);
  return { train: dated.slice(0, cut), test: dated.slice(cut) };
}
function categoryGate(rs: typeof rows, keys: string[], lambda: number) {
  const cats = new Map<string, typeof rows>();
  for (const r of rs) { const k = r.p.category ?? 'Uncategorised'; const l = cats.get(k) ?? []; l.push(r); cats.set(k, l); }
  const y: number[] = []; const p: number[] = [];
  for (const [cat, list] of [...cats.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1))) {
    if (list.length < 8) continue;
    const train = rs.filter((r) => (r.p.category ?? 'Uncategorised') !== cat);
    const fit = fitOdds(train, keys as never, 'none', lambda);
    for (const r of list) { y.push(r.y); p.push(predictOdds(fit, r.p, r.age).p); }
  }
  return { y, p };
}
interface Ev { tA: number; tB: number; cA: number; cB: number; tP: number[]; tY: number[] }
const cache = new Map<string, Ev>();
function evalOdds(keys: string[], lambda: number): Ev {
  const k = [...keys].sort().join(',') + '|' + lambda;
  const hit = cache.get(k); if (hit) return hit;
  const { train, test } = temporalSplit(rows);
  const tFit = fitOdds(train, keys as never, 'none', lambda);
  const tP = test.map((r) => predictOdds(tFit, r.p, r.age).p);
  const tY = test.map((r) => r.y);
  const tM = gateMetrics(tY, tP);
  const cg = categoryGate(rows, keys, lambda);
  const cM = gateMetrics(cg.y, cg.p);
  const ev: Ev = { tA: tM.auc, tB: tM.brier, cA: cM.auc, cB: cM.brier, tP, tY };
  cache.set(k, ev);
  return ev;
}
function cvOf(keys: string[], lambda: number) {
  const y: number[] = []; const p: number[] = [];
  for (let fold = 0; fold < 5; fold++) {
    const train = rows.filter((r) => slugHash(r.p.slug) !== fold);
    const test = rows.filter((r) => slugHash(r.p.slug) === fold);
    const f = fitOdds(train, keys as never, 'none', lambda);
    for (const r of test) { y.push(r.y); p.push(predictOdds(f, r.p, r.age).p); }
  }
  return gateMetrics(y, p);
}
function passes(cur: Ev, next: Ev): boolean {
  const brierDownBoth = next.tB < cur.tB && next.cB < cur.cB;
  const aucUp = (next.tA > cur.tA && next.cA >= cur.cA) || (next.cA > cur.cA && next.tA >= cur.tA);
  const brierNotUp = next.tB <= cur.tB && next.cB <= cur.cB;
  return brierDownBoth || (aucUp && brierNotUp);
}
function bootDiff(base: Ev, cand: Ev): { median: number; sharePos: number } {
  let seed = 1234567;
  const rnd = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
  const n = base.tY.length;
  const diffs: number[] = [];
  for (let rep = 0; rep < 500; rep++) {
    const idx = Array.from({ length: n }, () => Math.floor(rnd() * n));
    const y = idx.map((i) => base.tY[i]!);
    if (y.every((v) => v === y[0])) continue;
    const a1 = gateMetrics(y, idx.map((i) => base.tP[i]!)).auc;
    const a2 = gateMetrics(y, idx.map((i) => cand.tP[i]!)).auc;
    diffs.push(a2 - a1);
  }
  diffs.sort((a, b) => a - b);
  return { median: diffs[Math.floor(diffs.length / 2)]!, sharePos: diffs.filter((d) => d > 0).length / diffs.length };
}

const R8 = ['logtvl', 'logage', 'logage2', 'mom_missing', 'age_missing', 'old_flag', 'tvl_age', 'cat_share', 'age_cat', 'logtvl2', 'age_mid_flag', 'catrate10', 'mom_cat_rel', 'age2_cat', 'cat_n', 'peer_chain', 'tvl_hinge8'];
const base = evalOdds(R8, 0.5);
const baseCv = cvOf(R8, 0.5);
console.log(`R8 baseline: tAUC ${base.tA} tBrier ${base.tB} cAUC ${base.cA} cBrier ${base.cB} | CV AUC ${baseCv.auc} Brier ${baseCv.brier}`);

const ADDS = ['peer', 'peer_cat', 'peer_tvlw', 'peer30', 'peer5', 'peer_kernel', 'peer_shrunk', 'mom', 'chains', 'catrate', 'mom_tvl', 'rel_size', 'mom_age', 'tvl_pct', 'mom_raw', 'mom_abs', 'young_flag', 'tvl_per_chain', 'chains_tvl', 'eth_flag', 'sol_flag', 'l2_count', 'multi_chain', 'mom_pct_cat', 'mom_sign_tvl', 'mom_sq', 'age_hinge', 'cat_mom_med', 'name_len', 'mom_catrate', 'tvl_z_cat', 'peer_chain_cat', 'peer_era', 'peer_recent', 'age_pct_cat', 'mom_z_cat', 'era_2024', 'era_pre2022', 'tvl_band_mid', 'tvl_giant', 'young_big', 'old_small', 'peer_chain_tvl', 'mom_peer', 'cat_mom_sd', 'noneth_flag', 'btc_flag', 'age_vs_catlive', 'tvl_rank_cat', 'mom_pos', 'mom_neg', 'tvl_hinge7lo', 'chains_sq', 'age_x_peer'];
const LAMBDAS = [0.15, 0.2, 0.25, 0.35, 0.65, 0.75, 1.5];

interface State { keys: string[]; lambda: number; ev: Ev; label: string }
const score = (ev: Ev) => ev.tB + ev.cB - 0.3 * (ev.tA + ev.cA);
let beam: State[] = [{ keys: [...R8], lambda: 0.5, ev: base, label: 'radar-8' }];
const visited: State[] = [...beam];
for (let round = 1; round <= 5; round++) {
  const expansions: State[] = [];
  for (const st of beam) {
    const singles: { label: string; keys: string[]; lambda: number; ev: Ev }[] = [];
    for (const add of ADDS) {
      if (st.keys.includes(add)) continue;
      const keys = [...st.keys, add];
      const ev = evalOdds(keys, st.lambda);
      singles.push({ label: add, keys, lambda: st.lambda, ev });
      if (passes(base, ev)) expansions.push({ keys, lambda: st.lambda, ev, label: `${st.label} + ${add}` });
    }
    for (const lam of LAMBDAS) {
      if (lam === st.lambda) continue;
      const ev = evalOdds(st.keys, lam);
      singles.push({ label: `lambda ${lam}`, keys: st.keys, lambda: lam, ev });
      if (passes(base, ev)) expansions.push({ keys: st.keys, lambda: lam, ev, label: `${st.label} lambda ${lam}` });
    }
    const shortlist = singles.filter((x) => x.ev.tB + x.ev.cB <= st.ev.tB + st.ev.cB + 0.004).sort((a, b) => (a.ev.tB + a.ev.cB) - (b.ev.tB + b.ev.cB)).slice(0, 6);
    for (let i = 0; i < shortlist.length; i++) for (let j = i + 1; j < shortlist.length; j++) {
      const a = shortlist[i]!, b = shortlist[j]!;
      const keys = [...new Set([...a.keys, ...b.keys])];
      const lambda = a.lambda !== st.lambda ? a.lambda : b.lambda;
      const ev = evalOdds(keys, lambda);
      if (passes(base, ev)) expansions.push({ keys, lambda, ev, label: `${st.label} + ${a.label} + ${b.label}` });
    }
    for (const key of st.keys) {
      if (st.keys.length <= 6) continue;
      const keys = st.keys.filter((k) => k !== key);
      const ev = evalOdds(keys, st.lambda);
      if (passes(base, ev)) expansions.push({ keys, lambda: st.lambda, ev, label: `${st.label} - ${key}` });
    }
  }
  if (expansions.length === 0) { console.log(`round ${round}: no expansions pass`); break; }
  expansions.sort((a, b) => score(a.ev) - score(b.ev));
  const seen = new Set<string>();
  beam = [];
  for (const e of expansions) {
    const k = [...e.keys].sort().join(',') + '|' + e.lambda;
    if (seen.has(k)) continue;
    seen.add(k); beam.push(e); visited.push(e);
    if (beam.length >= 4) break;
  }
  const byAuc = [...expansions].sort((a, b) => b.ev.tA - a.ev.tA)[0]!;
  if (!beam.some((e) => [...e.keys].sort().join(',') === [...byAuc.keys].sort().join(',') && e.lambda === byAuc.lambda)) beam.push(byAuc);
  console.log(`round ${round}: ${expansions.length} passing expansions; beam best tAUC ${beam[0]!.ev.tA} tB ${beam[0]!.ev.tB} cAUC ${beam[0]!.ev.cA} cB ${beam[0]!.ev.cB} [${beam[0]!.label}]`);
}

console.log('\n--- finalists: CV guard + bootstrap vs radar-8 ---');
const contenders = [...visited].sort((a, b) => score(a.ev) - score(b.ev)).slice(0, 10);
let winner: (State & { cvA: number; cvB: number; bd: { median: number; sharePos: number } }) | null = null;
for (const st of contenders) {
  if (st.label === 'radar-8') continue;
  const cv = cvOf(st.keys, st.lambda);
  const guard = cv.auc >= baseCv.auc && cv.brier <= baseCv.brier;
  const bd = bootDiff(base, st.ev);
  console.log(`${guard ? 'CV PASS' : 'CV FAIL'} cvAUC ${cv.auc} cvB ${cv.brier} bootMed ${bd.median.toFixed(4)} share>0 ${(bd.sharePos * 100).toFixed(1)}% | tAUC ${st.ev.tA} tB ${st.ev.tB} cAUC ${st.ev.cA} cB ${st.ev.cB} | ${st.label} | keys=${st.keys.join(',')} lambda=${st.lambda}`);
  if (guard && bd.median > 0) {
    const combined = st.ev.tB + st.ev.cB + cv.brier - 0.3 * (st.ev.tA + st.ev.cA + cv.auc);
    if (!winner || combined < winner.ev.tB + winner.ev.cB + winner.cvB - 0.3 * (winner.ev.tA + winner.ev.cA + winner.cvA)) winner = { ...st, cvA: cv.auc, cvB: cv.brier, bd };
  }
}
console.log(winner ? `\nWINNER: ${winner.label}\nkeys=${winner.keys.join(',')}\nlambda=${winner.lambda}\ntAUC ${base.tA}->${winner.ev.tA} tBrier ${base.tB}->${winner.ev.tB} cAUC ${base.cA}->${winner.ev.cA} cBrier ${base.cB}->${winner.ev.cB} cvAUC ${baseCv.auc}->${winner.cvA} cvBrier ${baseCv.brier}->${winner.cvB}` : '\nNO WINNER: radar-8 stands');
