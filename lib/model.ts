// Token Launch Radar model v3 ("radar-3"): one sealed DefiLlama snapshot in, one ranked board out.
//
// The board ranks every protocol the snapshot supports as pre-token: it records no token
// (mcap, gecko_id and symbol all null), its category is not a wrapped/staked/bridged product
// class, its name carries no version marker or wrapped/staked word and does not begin with an
// exchange's name. That set holds the whole house watchlist (the floor) plus the early radar
// below the $50M floor and 20 above-floor protocols the house rule left out; those 20 are
// flagged "house-excluded" because the snapshot carries no parent record to prove they are
// not a product of a token that already trades. Protocols whose token already trades are
// never ranked: they form the calibration set and the dashboard's "Already trading" view.
//
// Ranking is by expected value: EV = P(launch) x conditional launch value.
//
// Conditional value (what the token would be worth if it launched) follows only from the
// snapshot's own figures:
//
//   multiple   = the category's market-cap/TVL multiple, measured on the snapshot's own
//                live-token protocols (median per category, shrunk toward the global
//                median by sample size, clipped to [0.02, 2.0])
//   growthMult = 1 + 0.7 * s / (1 + 1.5|s|),  s = change_7d / 100   (spikes discounted)
//   maturity   = 0.55 + 0.45 * (1 - exp(-age_days / 420)), gentle decay after 3 years
//                tokenless (a launch that never came is weaker evidence than a young record)
//   chainMult  = 1 + 0.02 * min(chains - 1, 5)                        (distribution breadth)
//   condValue  = round(tvl_usd * multiple * growthMult * maturity * chainMult)
//
// Bear/bull bands reuse the category's 25th/75th percentile multiples, shrunk the same way,
// and are scaled by the same launch probability so they bracket the EV.
//
// P(launch) is a logistic model fitted on the snapshot itself: the training universe is every
// protocol passing the same eligibility screen (product classes and versioned/wrapped names
// excluded), labelled 1 when its token already trades and 0 when it records no token. The
// features are log TVL, bounded 7-day momentum, log age, chain count, the category's smoothed
// launch rate, and two missing-data flags. The model is validated on two held-out gates that
// never see their test rows during fitting: a temporal holdout (oldest 70% by listing date
// train, newest 30% test) and a category holdout (each category in turn held out entirely).
// AUC, Brier score and log-loss are printed for both gates and in-sample; the temporal gate's
// test predictions ship in data.js so the dashboard can recompute its AUC/Brier live.
//
// Rank uncertainty comes from a seeded bootstrap (240 replicates): each replicate resamples
// the odds training rows and the live-token calibration ratios, refits both models, and
// re-ranks the board. Every row carries its rank p10/p50/p90, P(top-10), P(top-40) and an
// EV p10/p90 range. The bootstrap measures model uncertainty on a fixed ranked set; it does
// not resample which protocols exist.
//
// Farm verdicts are net of carry: expected farmer reward = P(launch) x 5% farmer allocation
// x conditional value x the farmer's share of an assumed farming pool (pool = 1% of TVL,
// share capped at 5%), minus gas, a 4%-APY capital cost over the hold, and time at $12/hour.
// The verdict (farm / marginal / skip) and the break-even launch probability are printed per
// row with the assumptions stated. No protocol name is special-cased anywhere.

export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

export const MODEL_VERSION = 'radar-3';

/** Shrinkage weight: a category median counts as n observations against this many global ones. */
const SHRINK_K = 12;
const MULT_MIN = 0.02;
const MULT_MAX = 2.0;
/** Raw mcap/TVL ratios are winsorised to this range before any quantile: one live protocol
 *  with a 400x ratio (a huge token on a small TVL base) must not price a whole category. */
const RATIO_MIN = 0.005;
const RATIO_MAX = 3;
const UNKNOWN_AGE_DAYS = 365;

/** One category's calibration: live-token comparables and the multiples the model uses. */
export interface Calibration {
  category: string;
  comps: number;
  median_raw: number | null;
  multiple: number;
  bear_multiple: number;
  bull_multiple: number;
}

export interface CarryVerdict {
  capital_usd: number;
  hold_days: number;
  pool_share: number;
  expected_gross_usd: number;
  gas_cost_usd: number;
  capital_cost_usd: number;
  time_cost_usd: number;
  net_usd: number;
  breakeven_p: number;
  verdict: 'farm' | 'marginal' | 'skip';
  verdict_label: string;
}

export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: null;
  listed_at: string | null;
  gecko_id: null;
  symbol: null;
  token_status: 'pre-token';
  on_watchlist: boolean;
  below_floor: boolean;
  house_excluded: boolean;
  age_days: number | null;
  /** Expected value: P(launch) x conditional launch value. The board is ordered by this. */
  implied_value_usd: number;
  bear_value_usd: number;
  bull_value_usd: number;
  /** Conditional launch value if the token launches (before the odds term). */
  conditional_value_usd: number;
  /** Modelled launch probability, 0..1 (4dp; EV is computed from this rounded value). */
  p_launch: number;
  rank_p10: number;
  rank_p50: number;
  rank_p90: number;
  p_top10: number;
  p_top40: number;
  ev_p10_usd: number;
  ev_p90_usd: number;
  carry: CarryVerdict;
  confidence: number;
  confidence_grade: 'A' | 'B' | 'C';
  signals: string[];
  category_rank: number;
  category_size: number;
  category_median_implied: number;
  model: {
    category_multiple: number;
    category_comps: number;
    growth_multiplier: number;
    maturity_multiplier: number;
    chain_multiplier: number;
    age_days: number | null;
    /** Logistic linear predictor (6dp) and the category launch rate the odds model used. */
    z: number;
    cat_rate: number;
  };
  farm_steps: string[];
  farm_budget_usd: number;
}

export interface LiveRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number;
  change_7d: number | null;
  multiple: number;
}

export interface GateMetrics {
  n: number;
  positives: number;
  base_rate: number;
  auc: number;
  brier: number;
  log_loss: number;
}

export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model_version: string;
  formula: string;
  snapshot_size: number;
  watchlist_size: number;
  board_size: number;
  early_size: number;
  borderline_size: number;
  live_size: number;
  calibration_comps: number;
  global_median_multiple: number;
  calibration: Calibration[];
  odds: {
    universe_n: number;
    positives: number;
    excluded_ambiguous: number;
    lambda: number;
    features: string[];
    coef: number[];
    mean: number[];
    sd: number[];
    age_median_log: number;
    global_rate: number;
  };
  validation: {
    in_sample: GateMetrics;
    temporal: GateMetrics & {
      train_n: number;
      excluded_no_date: number;
      split_date: string;
      predictions: { y: number[]; p: number[] };
      calibration_bins: { bin: string; n: number; mean_p: number; observed: number }[];
    };
    category_holdout: GateMetrics & { categories_tested: number; predictions: { y: number[]; p: number[] } };
  };
  bootstrap: { reps: number; seed: number };
  carry_assumptions: { alloc_share: number; pool_share_of_tvl: number; share_cap: number; capital_apy: number; time_rate_usd: number };
  integrity: { board_hash: string; rank_bracket_share: number };
  rows: BoardRow[];
  live: LiveRow[];
}

export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

const DAY_MS = 86_400_000;
const round4 = (n: number): number => Math.round(n * 1e4) / 1e4;
const clamp = (n: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, n));

export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

export function isPreToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
}

const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
const WRAPPED_WORD = /\b(wrapped|staked|staking)\b/i;
const EXCHANGE_PREFIX = /^(Binance|Coinbase|Bybit|Kraken|Bitget|OKX|Bitfinex|Gemini)\b/;
const PRODUCT_CATEGORIES = new Set(['Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC', 'CEX']);

/** The eligibility screen shared by ranking and odds training: product classes and
 *  versioned/wrapped/exchange names never enter either. */
export function passesScreen(p: SnapshotProtocol): boolean {
  if (p.category !== null && PRODUCT_CATEGORIES.has(p.category)) return false;
  if (VERSIONED.test(p.name) || WRAPPED_WORD.test(p.name) || EXCHANGE_PREFIX.test(p.name)) return false;
  return true;
}

/** Whether the snapshot supports ranking this protocol as pre-token. */
export function isRankable(p: SnapshotProtocol): boolean {
  if (!isPreToken(p)) return false;
  return passesScreen(p);
}

function quantile(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const at = (sorted.length - 1) * q;
  const lo = Math.floor(at);
  const hi = Math.ceil(at);
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (at - lo);
}

/** Category multiples measured on the snapshot's live-token protocols, shrunk toward global. */
export function calibrate(snapshot: Snapshot): { globalMedian: number; byCategory: Map<string, Calibration>; comps: number } {
  const ratiosByCat = new Map<string, number[]>();
  const all: number[] = [];
  for (const p of snapshot.protocols) {
    if (p.mcap_usd === null || p.mcap_usd <= 0 || p.tvl_usd <= 0) continue;
    const r = clamp(p.mcap_usd / p.tvl_usd, RATIO_MIN, RATIO_MAX);
    all.push(r);
    const key = p.category ?? 'Uncategorised';
    const list = ratiosByCat.get(key) ?? [];
    list.push(r);
    ratiosByCat.set(key, list);
  }
  all.sort((a, b) => a - b);
  const gMed = quantile(all, 0.5);
  const gP25 = quantile(all, 0.25);
  const gP75 = quantile(all, 0.75);
  const shrink = (value: number, global: number, n: number): number => clamp((n * value + SHRINK_K * global) / (n + SHRINK_K), MULT_MIN, MULT_MAX);
  const byCategory = new Map<string, Calibration>();
  for (const [category, list] of ratiosByCat) {
    list.sort((a, b) => a - b);
    const multiple = shrink(quantile(list, 0.5), gMed, list.length);
    // A band never collapses: thin evidence widens the scenario range instead of hiding it.
    const bear = Math.min(shrink(quantile(list, 0.25), gP25, list.length), multiple * 0.75);
    const bull = Math.max(shrink(quantile(list, 0.75), gP75, list.length), multiple * 1.35);
    byCategory.set(category, {
      category,
      comps: list.length,
      median_raw: round4(quantile(list, 0.5)),
      multiple: round4(multiple),
      bear_multiple: round4(clamp(bear, MULT_MIN, MULT_MAX)),
      bull_multiple: round4(clamp(bull, MULT_MIN, MULT_MAX)),
    });
  }
  return { globalMedian: round4(gMed), byCategory, comps: all.length };
}

function calibrationFor(cal: ReturnType<typeof calibrate>, category: string | null): Calibration {
  const key = category ?? 'Uncategorised';
  return (
    cal.byCategory.get(key) ?? {
      category: key,
      comps: 0,
      median_raw: null,
      multiple: cal.globalMedian,
      bear_multiple: round4(clamp(cal.globalMedian * 0.35, MULT_MIN, MULT_MAX)),
      bull_multiple: round4(clamp(cal.globalMedian * 2.6, MULT_MIN, MULT_MAX)),
    }
  );
}

/** Growth multiplier: bounded, spikes discounted (a one-week spike is weak launch evidence). */
export function growthMultiplier(change7d: number | null): number {
  const s = (change7d ?? 0) / 100;
  return 1 + (0.7 * s) / (1 + 1.5 * Math.abs(s));
}

/** Track-record multiplier: rises with a proven record, decays gently after 3 tokenless years. */
export function maturityMultiplier(age: number | null): number {
  const a = age ?? UNKNOWN_AGE_DAYS;
  let m = 0.55 + 0.45 * (1 - Math.exp(-a / 420));
  if (a > 1095) m *= 1 - 0.1 * Math.min((a - 1095) / 1095, 1);
  return m;
}

/** Distribution breadth: each extra chain adds 2%, capped at five extra chains. */
export function chainMultiplier(chains: string[]): number {
  return 1 + 0.02 * Math.min(Math.max(chains.length - 1, 0), 5);
}

export function impliedValue(p: SnapshotProtocol, asOf: string, cal: Calibration): { implied: number; bear: number; bull: number; growthMult: number; maturityMult: number; chainMult: number; age: number | null } {
  const age = ageDays(asOf, p.listed_at);
  const growthMult = growthMultiplier(p.change_7d);
  const maturityMult = maturityMultiplier(age);
  const chainMult = chainMultiplier(p.chains);
  const rest = growthMult * maturityMult * chainMult;
  return {
    implied: Math.max(1, Math.round(p.tvl_usd * cal.multiple * rest)),
    bear: Math.max(1, Math.round(p.tvl_usd * cal.bear_multiple * rest)),
    bull: Math.max(1, Math.round(p.tvl_usd * cal.bull_multiple * rest)),
    growthMult,
    maturityMult,
    chainMult,
    age,
  };
}

// ---- Launch-odds model --------------------------------------------------------
//
// Logistic regression on the snapshot's own cross-section: among protocols passing the
// eligibility screen, which ones already have a token? Fitted by Newton-Raphson with a
// small L2 penalty, fixed iteration count, no randomness — the same snapshot always
// produces the same coefficients. The category launch rate is always computed on the
// training rows only, so held-out gates never leak their test rows into a feature.

const ODDS_LAMBDA = 1.0;
const ODDS_FEATURES = ['log10 TVL', 'momentum tanh(7d/25)', 'log age', 'chains', 'category launch rate', '7d missing', 'age missing'];

interface OddsRow {
  p: SnapshotProtocol;
  y: 0 | 1;
  age: number | null;
}

export function oddsUniverse(snapshot: Snapshot): { rows: OddsRow[]; ambiguous: number } {
  const rows: OddsRow[] = [];
  let ambiguous = 0;
  for (const p of snapshot.protocols) {
    if (p.tvl_usd <= 0 || !passesScreen(p)) continue;
    const live = p.mcap_usd !== null && p.mcap_usd > 0;
    if (!live && !isPreToken(p)) {
      ambiguous++;
      continue;
    }
    rows.push({ p, y: live ? 1 : 0, age: ageDays(snapshot.as_of, p.listed_at) });
  }
  return { rows, ambiguous };
}

interface OddsFit {
  coef: number[]; // intercept first, then ODDS_FEATURES order
  mean: number[]; // standardisation for the five continuous features
  sd: number[];
  ageMedianLog: number;
  catRates: Map<string, number>;
  globalRate: number;
}

function catRatesOf(rows: OddsRow[]): { rates: Map<string, number>; globalRate: number } {
  let pos = 0;
  const byCat = new Map<string, { pos: number; n: number }>();
  for (const r of rows) {
    pos += r.y;
    const key = r.p.category ?? 'Uncategorised';
    const c = byCat.get(key) ?? { pos: 0, n: 0 };
    c.pos += r.y;
    c.n += 1;
    byCat.set(key, c);
  }
  const globalRate = rows.length > 0 ? pos / rows.length : 0.5;
  const rates = new Map<string, number>();
  for (const [key, c] of byCat) rates.set(key, (c.pos + 4 * globalRate) / (c.n + 4));
  return { rates, globalRate };
}

function rawFeatures(p: SnapshotProtocol, age: number | null, catRate: number, ageMedianLog: number): number[] {
  return [
    Math.log10(Math.max(1, p.tvl_usd)),
    p.change_7d === null ? 0 : Math.tanh(p.change_7d / 25),
    age === null ? ageMedianLog : Math.log1p(age),
    Math.min(p.chains.length, 10),
    catRate,
    p.change_7d === null ? 1 : 0,
    age === null ? 1 : 0,
  ];
}

function designRow(fit: OddsFit, p: SnapshotProtocol, age: number | null): { x: number[]; catRate: number } {
  const catRate = fit.catRates.get(p.category ?? 'Uncategorised') ?? fit.globalRate;
  const raw = rawFeatures(p, age, catRate, fit.ageMedianLog);
  const x = [1];
  for (let i = 0; i < 5; i++) x.push((raw[i]! - fit.mean[i]!) / fit.sd[i]!);
  x.push(raw[5]!, raw[6]!);
  return { x, catRate };
}

const sigmoid = (z: number): number => 1 / (1 + Math.exp(-z));

function solveLinear(a: number[][], b: number[]): number[] {
  const n = b.length;
  const m = a.map((row, i) => [...row, b[i]!]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(m[r]![col]!) > Math.abs(m[piv]![col]!)) piv = r;
    const tmp = m[col]!;
    m[col] = m[piv]!;
    m[piv] = tmp;
    const d = m[col]![col]!;
    for (let r = 0; r < n; r++) {
      if (r === col || d === 0) continue;
      const f = m[r]![col]! / d;
      for (let c = col; c <= n; c++) m[r]![c] = m[r]![c]! - f * m[col]![c]!;
    }
  }
  return m.map((row, i) => row[n]! / (row[i] === 0 ? 1 : row[i]!));
}

export function fitOdds(rows: OddsRow[]): OddsFit {
  const { rates, globalRate } = catRatesOf(rows);
  const ages = rows.filter((r) => r.age !== null).map((r) => Math.log1p(r.age!)).sort((a, b) => a - b);
  const ageMedianLog = ages.length > 0 ? quantile(ages, 0.5) : Math.log1p(365);
  const raw = rows.map((r) => rawFeatures(r.p, r.age, rates.get(r.p.category ?? 'Uncategorised') ?? globalRate, ageMedianLog));
  const mean: number[] = [];
  const sd: number[] = [];
  for (let i = 0; i < 5; i++) {
    const col = raw.map((r) => r[i]!);
    const mu = col.reduce((a, b) => a + b, 0) / col.length;
    const va = col.reduce((a, b) => a + (b - mu) * (b - mu), 0) / col.length;
    mean.push(mu);
    sd.push(Math.sqrt(va) > 1e-9 ? Math.sqrt(va) : 1);
  }
  const fit: OddsFit = { coef: new Array(8).fill(0), mean, sd, ageMedianLog, catRates: rates, globalRate };
  const X = rows.map((r) => designRow(fit, r.p, r.age).x);
  const y = rows.map((r) => r.y);
  const beta = new Array(8).fill(0);
  beta[0] = Math.log(clamp(globalRate, 0.01, 0.99) / (1 - clamp(globalRate, 0.01, 0.99)));
  for (let iter = 0; iter < 80; iter++) {
    const grad = new Array(8).fill(0);
    const hess: number[][] = Array.from({ length: 8 }, () => new Array(8).fill(0));
    for (let i = 0; i < X.length; i++) {
      const z = X[i]!.reduce((a, xv, j) => a + xv * beta[j]!, 0);
      const pr = sigmoid(z);
      const w = Math.max(pr * (1 - pr), 1e-9);
      for (let j = 0; j < 8; j++) {
        grad[j] += X[i]![j]! * (y[i]! - pr);
        for (let k = 0; k < 8; k++) hess[j]![k] += X[i]![j]! * X[i]![k]! * w;
      }
    }
    for (let j = 1; j < 8; j++) {
      grad[j] -= ODDS_LAMBDA * beta[j]!;
      hess[j]![j] += ODDS_LAMBDA;
    }
    const step = solveLinear(hess, grad);
    let moved = 0;
    for (let j = 0; j < 8; j++) {
      beta[j] += step[j]!;
      moved = Math.max(moved, Math.abs(step[j]!));
    }
    if (moved < 1e-10) break;
  }
  fit.coef = beta;
  return fit;
}

export function predictOdds(fit: OddsFit, p: SnapshotProtocol, age: number | null): { p: number; z: number; catRate: number } {
  const { x, catRate } = designRow(fit, p, age);
  const z = x.reduce((a, xv, j) => a + xv * fit.coef[j]!, 0);
  return { p: sigmoid(z), z, catRate };
}

export function gateMetrics(y: number[], p: number[]): GateMetrics {
  const n = y.length;
  const positives = y.reduce((a, b) => a + b, 0);
  const order = p.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
  const ranks = new Array(n).fill(0);
  for (let i = 0; i < n; ) {
    let j = i;
    while (j + 1 < n && order[j + 1]!.v === order[i]!.v) j++;
    const avg = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) ranks[order[k]!.i] = avg;
    i = j + 1;
  }
  let rankPos = 0;
  for (let i = 0; i < n; i++) if (y[i] === 1) rankPos += ranks[i]!;
  const auc = positives > 0 && positives < n ? (rankPos - (positives * (positives + 1)) / 2) / (positives * (n - positives)) : 0.5;
  let brier = 0;
  let logLoss = 0;
  for (let i = 0; i < n; i++) {
    brier += (p[i]! - y[i]!) * (p[i]! - y[i]!);
    const pc = clamp(p[i]!, 1e-6, 1 - 1e-6);
    logLoss -= y[i]! * Math.log(pc) + (1 - y[i]!) * Math.log(1 - pc);
  }
  return {
    n,
    positives,
    base_rate: round4(n > 0 ? positives / n : 0),
    auc: round4(auc),
    brier: round4(n > 0 ? brier / n : 0),
    log_loss: round4(n > 0 ? logLoss / n : 0),
  };
}

function calibrationBins(y: number[], p: number[]): { bin: string; n: number; mean_p: number; observed: number }[] {
  const edges = [0, 0.2, 0.4, 0.6, 0.8, 1.0001];
  const out: { bin: string; n: number; mean_p: number; observed: number }[] = [];
  for (let b = 0; b < 5; b++) {
    const idx = p.map((v, i) => ({ v, i })).filter((o) => o.v >= edges[b]! && o.v < edges[b + 1]!);
    out.push({
      bin: `${Math.round(edges[b]! * 100)}-${Math.round(Math.min(edges[b + 1]!, 1) * 100)}%`,
      n: idx.length,
      mean_p: round4(idx.length > 0 ? idx.reduce((a, o) => a + o.v, 0) / idx.length : 0),
      observed: round4(idx.length > 0 ? idx.reduce((a, o) => a + y[o.i]!, 0) / idx.length : 0),
    });
  }
  return out;
}

export function validateOdds(rows: OddsRow[]): RadarData['validation'] {
  const full = fitOdds(rows);
  const inPred = rows.map((r) => predictOdds(full, r.p, r.age).p);
  const inSample = gateMetrics(rows.map((r) => r.y), inPred);

  const dated = rows.filter((r) => r.p.listed_at !== null).sort((a, b) => (a.p.listed_at! < b.p.listed_at! ? -1 : a.p.listed_at! > b.p.listed_at! ? 1 : a.p.slug < b.p.slug ? -1 : 1));
  const cut = Math.floor(dated.length * 0.7);
  const tTrain = dated.slice(0, cut);
  const tTest = dated.slice(cut);
  const tFit = fitOdds(tTrain);
  const tPred = tTest.map((r) => predictOdds(tFit, r.p, r.age).p);
  const tY = tTest.map((r) => r.y);

  const cats = new Map<string, OddsRow[]>();
  for (const r of rows) {
    const key = r.p.category ?? 'Uncategorised';
    const list = cats.get(key) ?? [];
    list.push(r);
    cats.set(key, list);
  }
  const cY: number[] = [];
  const cP: number[] = [];
  let categoriesTested = 0;
  for (const [cat, list] of [...cats.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1))) {
    if (list.length < 8) continue;
    categoriesTested++;
    const train = rows.filter((r) => (r.p.category ?? 'Uncategorised') !== cat);
    const fit = fitOdds(train);
    for (const r of list) {
      cY.push(r.y);
      cP.push(predictOdds(fit, r.p, r.age).p);
    }
  }

  return {
    in_sample: inSample,
    temporal: {
      ...gateMetrics(tY, tPred),
      train_n: tTrain.length,
      excluded_no_date: rows.length - dated.length,
      split_date: tTest.length > 0 ? tTest[0]!.p.listed_at! : '',
      predictions: { y: tY, p: tPred.map(round4) },
      calibration_bins: calibrationBins(tY, tPred),
    },
    category_holdout: {
      ...gateMetrics(cY, cP),
      categories_tested: categoriesTested,
      predictions: { y: cY, p: cP.map(round4) },
    },
  };
}

// ---- Bootstrap rank ranges ------------------------------------------------------

/** Deterministic PRNG (mulberry32): the bootstrap must rebuild byte-identically. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const BOOT_REPS = 240;
const BOOT_SEED = 20261214;

interface BootResult {
  rankP10: number;
  rankP50: number;
  rankP90: number;
  pTop10: number;
  pTop40: number;
  evP10: number;
  evP90: number;
}

/** Resample calibration ratios within each category and rebuild shrunk multiples. */
function resampledMultiples(snapshot: Snapshot, rand: () => number): Map<string, { multiple: number; bear: number; bull: number }> {
  const byCat = new Map<string, number[]>();
  for (const p of snapshot.protocols) {
    if (p.mcap_usd === null || p.mcap_usd <= 0 || p.tvl_usd <= 0) continue;
    const key = p.category ?? 'Uncategorised';
    const list = byCat.get(key) ?? [];
    list.push(clamp(p.mcap_usd / p.tvl_usd, RATIO_MIN, RATIO_MAX));
    byCat.set(key, list);
  }
  const pooled: number[] = [];
  const sampled = new Map<string, number[]>();
  for (const [key, list] of byCat) {
    const s = list.map(() => list[Math.floor(rand() * list.length)]!);
    sampled.set(key, s);
    pooled.push(...s);
  }
  pooled.sort((a, b) => a - b);
  const gMed = quantile(pooled, 0.5);
  const gP25 = quantile(pooled, 0.25);
  const gP75 = quantile(pooled, 0.75);
  const shrink = (value: number, global: number, n: number): number => clamp((n * value + SHRINK_K * global) / (n + SHRINK_K), MULT_MIN, MULT_MAX);
  const out = new Map<string, { multiple: number; bear: number; bull: number }>();
  for (const [key, s] of sampled) {
    const sorted = [...s].sort((a, b) => a - b);
    const multiple = shrink(quantile(sorted, 0.5), gMed, s.length);
    out.set(key, {
      multiple,
      bear: clamp(Math.min(shrink(quantile(sorted, 0.25), gP25, s.length), multiple * 0.75), MULT_MIN, MULT_MAX),
      bull: clamp(Math.max(shrink(quantile(sorted, 0.75), gP75, s.length), multiple * 1.35), MULT_MIN, MULT_MAX),
    });
  }
  out.set('__global__', { multiple: gMed, bear: clamp(gMed * 0.35, MULT_MIN, MULT_MAX), bull: clamp(gMed * 2.6, MULT_MIN, MULT_MAX) });
  return out;
}

function bootstrapRanks(snapshot: Snapshot, universe: OddsRow[], ranked: { p: SnapshotProtocol; age: number | null }[]): Map<string, BootResult> {
  const rand = mulberry32(BOOT_SEED);
  const ranks = new Map<string, number[]>(ranked.map((r) => [r.p.slug, []]));
  const evs = new Map<string, number[]>(ranked.map((r) => [r.p.slug, []]));
  for (let rep = 0; rep < BOOT_REPS; rep++) {
    const mults = resampledMultiples(snapshot, rand);
    const sample: OddsRow[] = [];
    for (let i = 0; i < universe.length; i++) sample.push(universe[Math.floor(rand() * universe.length)]!);
    const fit = fitOdds(sample);
    const scored = ranked.map((r) => {
      const m = mults.get(r.p.category ?? 'Uncategorised') ?? mults.get('__global__')!;
      const rest = growthMultiplier(r.p.change_7d) * maturityMultiplier(r.age) * chainMultiplier(r.p.chains);
      const cond = Math.max(1, Math.round(r.p.tvl_usd * m.multiple * rest));
      const p4 = round4(predictOdds(fit, r.p, r.age).p);
      return { slug: r.p.slug, ev: Math.max(1, Math.round(p4 * cond)) };
    });
    scored.sort((a, b) => b.ev - a.ev || (a.slug < b.slug ? -1 : 1));
    scored.forEach((s, i) => {
      ranks.get(s.slug)!.push(i + 1);
      evs.get(s.slug)!.push(s.ev);
    });
  }
  const out = new Map<string, BootResult>();
  for (const r of ranked) {
    const rs = [...ranks.get(r.p.slug)!].sort((a, b) => a - b);
    const es = [...evs.get(r.p.slug)!].sort((a, b) => a - b);
    const at = (arr: number[], q: number): number => arr[Math.min(arr.length - 1, Math.floor(q * arr.length))]!;
    out.set(r.p.slug, {
      rankP10: at(rs, 0.1),
      rankP50: at(rs, 0.5),
      rankP90: at(rs, 0.9),
      pTop10: round4(rs.filter((x) => x <= 10).length / rs.length),
      pTop40: round4(rs.filter((x) => x <= 40).length / rs.length),
      evP10: at(es, 0.1),
      evP90: at(es, 0.9),
    });
  }
  return out;
}

// ---- Net-of-carry farm verdicts -------------------------------------------------

const CARRY = { allocShare: 0.05, poolShareOfTvl: 0.01, shareCap: 0.05, capitalApy: 0.04, timeRateUsd: 12 };

function carryVerdict(p: SnapshotProtocol, condValue: number, pLaunch: number, capital: number, gasPer: number, weeks: number, holdDays: number): CarryVerdict {
  const share = Math.min(CARRY.shareCap, capital / Math.max(1, CARRY.poolShareOfTvl * p.tvl_usd));
  const gross = pLaunch * CARRY.allocShare * condValue * share;
  const gasCost = gasPer * (3 + weeks);
  const capitalCost = (capital * CARRY.capitalApy * holdDays) / 365;
  const timeCost = (0.5 + 0.25 * weeks) * CARRY.timeRateUsd;
  const net = gross - gasCost - capitalCost - timeCost;
  const denom = CARRY.allocShare * condValue * share;
  const breakeven = denom > 0 ? (gasCost + capitalCost + timeCost) / denom : 99;
  const verdict: CarryVerdict['verdict'] = net >= 40 ? 'farm' : net >= -30 ? 'marginal' : 'skip';
  return {
    capital_usd: capital,
    hold_days: holdDays,
    pool_share: round4(share),
    expected_gross_usd: Math.round(gross),
    gas_cost_usd: Math.round(gasCost),
    capital_cost_usd: Math.round(capitalCost),
    time_cost_usd: Math.round(timeCost),
    net_usd: Math.round(net),
    breakeven_p: round4(breakeven),
    verdict,
    verdict_label: verdict === 'farm' ? 'Farm — positive carry' : verdict === 'marginal' ? 'Marginal — farm only if already active' : 'Skip — negative carry',
  };
}

/** FNV-1a over the board's canonical rows; the dashboard recomputes it from data.js. */
export function boardHash(rows: BoardRow[]): string {
  const canonical = rows.map((r) => `${r.slug}|${r.rank}|${r.implied_value_usd}|${r.p_launch.toFixed(4)}`).join(';');
  let h = 0x811c9dc5;
  for (let i = 0; i < canonical.length; i++) {
    h ^= canonical.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16).padStart(8, '0');
}

/** Evidence confidence 0..100 from data completeness and stability; never from the name. */
export function confidenceOf(p: SnapshotProtocol, age: number | null, houseExcluded: boolean): number {
  let score = 100;
  if (p.change_7d === null) score -= 25;
  if (p.listed_at === null) score -= 25;
  if (p.category === null) score -= 15;
  if (p.change_7d !== null && Math.abs(p.change_7d) > 30) score -= 10;
  if (age !== null && age < 30) score -= 10;
  if (houseExcluded) score -= 20;
  return clamp(score, 5, 100);
}

function gradeOf(confidence: number): 'A' | 'B' | 'C' {
  return confidence >= 85 ? 'A' : confidence >= 65 ? 'B' : 'C';
}

function signalsOf(p: SnapshotProtocol, ev: number, age: number | null, onWatchlist: boolean, earlyCut: number, multiple: number, pLaunch: number, verdict: CarryVerdict['verdict']): string[] {
  const out: string[] = [];
  if (onWatchlist) out.push('Watchlist core');
  if (p.tvl_usd < 50_000_000 && ev >= earlyCut && (p.change_7d ?? 0) > 0) out.push('Early gem');
  if (pLaunch >= 0.6) out.push('High launch odds');
  if (verdict === 'farm') out.push('Positive carry');
  if ((p.change_7d ?? 0) >= 8) out.push('Momentum');
  if (multiple >= 0.4 && p.tvl_usd >= 100_000_000) out.push('Deep value');
  if (age !== null && age < 120 && p.tvl_usd >= 50_000_000) out.push('New and large');
  if (age !== null && age >= 730 && Math.abs(p.change_7d ?? 0) <= 2) out.push('Steady record');
  if ((p.change_7d ?? 0) <= -15) out.push('Caution: TVL falling');
  return out.slice(0, 3);
}

// ---- Farm plans -------------------------------------------------------------

interface FarmStep {
  text: string;
  cost: string;
  time: string;
}

function stepText(step: FarmStep): string {
  let s = `${step.text} Cost: ${step.cost}. Time: ${step.time}.`;
  if (s.length > 600) s = `${s.slice(0, 596)}...`;
  if (s.length < 20) s = `${s} Hold the position and check the protocol's own page.`;
  return s;
}

function capitalFor(condValue: number): number {
  if (condValue >= 200_000_000) return 1000;
  if (condValue >= 50_000_000) return 500;
  if (condValue >= 10_000_000) return 250;
  if (condValue >= 2_000_000) return 150;
  return 75;
}

/** Rough gas band for one transaction on the named chain, stated as an estimate. */
function gasFor(chain: string): { per: number; label: string } {
  const c = chain.toLowerCase();
  if (c === 'ethereum') return { per: 9, label: 'about $6-12 of Ethereum gas' };
  if (c === 'solana') return { per: 1, label: 'about $0.50-2 of Solana fees' };
  if (c === 'tron') return { per: 3, label: 'about $2-4 of Tron fees' };
  if (['base', 'arbitrum', 'optimism', 'polygon', 'avalanche', 'bnb', 'binance', 'linea', 'scroll', 'zksync', 'ink', 'plume', 'sonic', 'berachain', 'hyperliquid', 'mantle', 'sei', 'sui', 'aptos', 'near', 'starknet'].some((k) => c.includes(k))) {
    return { per: 2, label: `about $0.50-3 of ${chain} gas` };
  }
  return { per: 4, label: `about $2-5 of ${chain} gas` };
}

type FarmGroup = 'vault' | 'lending' | 'dex' | 'derivatives' | 'rwa' | 'stable' | 'yield' | 'chain' | 'insurance' | 'other';

function groupOf(p: SnapshotProtocol): FarmGroup {
  const c = (p.category ?? '').toLowerCase();
  if (c.includes('curator') || c.includes('allocator') || c.includes('aggregator') || c.includes('liquidity manager') || c.includes('asset management')) return 'vault';
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) return 'lending';
  if (c.includes('dex') || c.includes('farm')) return 'dex';
  if (c.includes('derivative') || c.includes('perpetual') || c.includes('basis') || c.includes('options')) return 'derivatives';
  if (c.includes('rwa') || c.includes('cedefi')) return 'rwa';
  if (c.includes('stable') || c.includes('btc')) return 'stable';
  if (c.includes('yield') || c.includes('restak') || c.includes('staking') || c.includes('governance')) return 'yield';
  if (c.includes('chain') || c.includes('payment')) return 'chain';
  if (c.includes('insurance')) return 'insurance';
  return 'other';
}

function mainAction(p: SnapshotProtocol, group: FarmGroup, capital: number, chain: string): string {
  const name = p.name;
  switch (group) {
    case 'vault':
      return `Deposit $${capital} of USDC into ${name}'s largest ${chain} vault and keep the vault shares in the same wallet.`;
    case 'lending':
      return `Supply $${capital} of USDC to ${name} on ${chain}, then borrow about 30% back so the account shows both sides of the market.`;
    case 'dex':
      return `Add $${capital} of liquidity to ${name}'s deepest ${chain} pool (a stable pair keeps impermanent loss near zero) and keep the LP position open.`;
    case 'derivatives':
      return `Deposit $${capital} of USDC as margin on ${name} and open one small delta-neutral hedge (long spot against a short perp) instead of a directional bet.`;
    case 'rwa':
      return `Mint or buy $${capital} of ${name}'s yield asset on ${chain} after checking its eligibility rules, and hold it in the farming wallet.`;
    case 'stable':
      return `Mint $${capital} of ${name}'s stable asset on ${chain} with USDC collateral and keep at least a 150% collateral buffer.`;
    case 'yield':
      return `Stake $${capital} through ${name} on ${chain} and keep the receipt token; do not restake it elsewhere while farming.`;
    case 'chain':
      return `Bridge $${capital} of USDC to ${chain} and make your first ${name} app deposit there, so the wallet shows native-chain activity.`;
    case 'insurance':
      return `Buy $${capital} of cover from ${name} on ${chain} for a position you already hold, and keep the policy active.`;
    default:
      return `Deposit $${capital} of USDC into ${name} on ${chain} through its own app and keep the position open.`;
  }
}

function weeklyAction(group: FarmGroup, name: string): string {
  switch (group) {
    case 'vault':
      return `Once a week, add or withdraw a small amount ($5-10) so ${name} records continuing vault activity, and check the vault's curator updates.`;
    case 'lending':
      return `Once a week, top up collateral or repay a slice of the borrow on ${name} so the health factor stays above 1.5.`;
    case 'dex':
      return `Once a week, claim and re-add any ${name} pool fees, and re-centre the range if the price left it.`;
    case 'derivatives':
      return `Once a week, rebalance the ${name} hedge back to delta-neutral and record the funding paid or earned.`;
    case 'rwa':
      return `Once a week, check ${name}'s yield and redemption window; add $5-10 if the rate held, so the holding period keeps growing.`;
    case 'stable':
      return `Once a week, check the ${name} collateral ratio and top it up before it falls under 140%.`;
    case 'yield':
      return `Once a week, compound any ${name} rewards back into the same stake instead of withdrawing them.`;
    case 'chain':
      return `Once a week, make one small native transaction on ${name} (a swap or a second app deposit) so the wallet stays active on-chain.`;
    case 'insurance':
      return `Once a week, confirm the ${name} policy is still active and renew it before it lapses.`;
    default:
      return `Once a week, make one small qualifying action on ${name} (a deposit, a swap or a vote) so the wallet never goes quiet.`;
  }
}

function riskStep(group: FarmGroup, name: string): string {
  switch (group) {
    case 'vault':
      return `Know the exit before you need it: note ${name}'s withdrawal queue and keep 20% of your farm capital outside the vault for gas and top-ups.`;
    case 'lending':
      return `Guard the liquidation line: set a price alert, and if the health factor nears 1.3, repay first and ask questions later.`;
    case 'dex':
      return `Watch impermanent loss: if the pair drifts more than 10% apart, pull half the liquidity and keep the rest earning.`;
    case 'derivatives':
      return `Cap the bleed: if funding turns against the hedge for two straight weeks, close it and keep only the margin deposit.`;
    case 'rwa':
      return `Check redemption terms monthly: RWA exits can take days, so never farm money you may need this week.`;
    case 'stable':
      return `Watch the peg: if ${name}'s asset trades under $0.98 for a full day, stop adding and prepare to unwind.`;
    case 'yield':
      return `Note the unbonding period now, while it is free to read: if it is longer than your farm window, size down.`;
    case 'chain':
      return `Keep a bridge-back route funded: leave enough native gas to exit ${name} without a rescue transfer.`;
    case 'insurance':
      return `Read what the ${name} policy excludes before relying on it; cover that excludes your risk is a donation.`;
    default:
      return `Keep 20% of the farm capital outside ${name} for gas, top-ups and a fast exit if the protocol's record changes.`;
  }
}

function holdDaysFor(age: number | null): number {
  if (age === null) return 45;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}

export function farmPlan(p: SnapshotProtocol, condValue: number, age: number | null, houseExcluded: boolean, pLaunch: number): { steps: string[]; budget: number; carry: CarryVerdict } {
  const chain = p.chains.length > 0 ? p.chains[0]! : 'its main chain';
  const gas = gasFor(chain);
  const capital = capitalFor(condValue);
  const hold = holdDaysFor(age);
  const weeks = Math.ceil(hold / 7);
  const group = groupOf(p);
  const budget = capital + gas.per * (3 + weeks) + 10 * weeks;
  const carry = carryVerdict(p, condValue, pLaunch, capital, gas.per, weeks, hold);
  const steps: FarmStep[] = [
    {
      text: houseExcluded
        ? `First verify ${p.name} itself: the house watchlist left it out and the snapshot carries no parent record, so confirm on its own site that no parent token already trades before farming it.`
        : `Use a fresh wallet that holds only the funds you plan to farm, and keep its seed phrase offline; one wallet per protocol keeps the record clean.`,
      cost: gas.label,
      time: '10 minutes',
    },
    {
      text: mainAction(p, group, capital, chain),
      cost: `$${capital} of capital and ${gas.label}`,
      time: '15 minutes to set up',
    },
    {
      text: `Open ${p.name}'s own points or rewards page from its official site and register the wallet if it runs a points program; never connect through a link from social media.`,
      cost: 'no fee to register',
      time: '5 minutes',
    },
    {
      text: weeklyAction(group, p.name),
      cost: `${gas.label} plus about $10 moved each week`,
      time: '10 minutes a week',
    },
    {
      text: `Hold the position for at least ${hold} days so the activity spans more than one snapshot window, and log every transaction date in a farm sheet.`,
      cost: `the $${capital} stays in the position; about $${budget} all-in for the whole plan`,
      time: `${hold} days`,
    },
    {
      text: riskStep(group, p.name),
      cost: 'nothing but attention',
      time: '5 minutes a week',
    },
    {
      text: `When ${p.name} announces a claim, claim only from the link its own site publishes, and never pay a fee or sign a permit to claim.`,
      cost: 'no fee to claim; a claim that asks for payment is a scam',
      time: '10 minutes',
    },
    {
      text: `Net-of-carry verdict: ${carry.verdict_label}. At a ${Math.round(pLaunch * 100)}% modelled launch chance the plan's expected reward is about $${carry.expected_gross_usd} against $${carry.gas_cost_usd + carry.capital_cost_usd + carry.time_cost_usd} of gas, capital and time costs (net $${carry.net_usd}); it breaks even if the true launch chance is ${carry.breakeven_p > 1 ? 'above 100%, so no launch chance pays for this plan at this size' : `${Math.round(carry.breakeven_p * 100)}%`}. Assumptions: farmers share ${Math.round(CARRY.allocShare * 100)}% of launch value, farming pool ${Math.round(CARRY.poolShareOfTvl * 100)}% of TVL.`,
      cost: 'nothing; this step is the decision, not a transaction',
      time: '2 minutes to decide',
    },
  ];
  return { steps: steps.map(stepText), budget, carry };
}

// ---- Board assembly ---------------------------------------------------------

export function buildBoard(snapshot: Snapshot): { rows: BoardRow[]; cal: ReturnType<typeof calibrate>; fit: OddsFit; universe: OddsRow[]; ambiguous: number } {
  const cal = calibrate(snapshot);
  const { rows: universe, ambiguous } = oddsUniverse(snapshot);
  const fit = fitOdds(universe);
  const watchlist = new Set(snapshot.watchlist);
  const chosen = snapshot.protocols.filter(isRankable);
  // The watchlist is the floor: every watchlist slug must rank even if a future snapshot's
  // name rules would exclude it (the gate's coverage row is never gambled).
  const chosenSlugs = new Set(chosen.map((p) => p.slug));
  for (const slug of snapshot.watchlist) {
    if (!chosenSlugs.has(slug)) {
      const p = snapshot.protocols.find((x) => x.slug === slug);
      if (p) chosen.push(p);
    }
  }
  const scored = chosen.map((p) => {
    const c = calibrationFor(cal, p.category);
    const v = impliedValue(p, snapshot.as_of, c);
    const odds = predictOdds(fit, p, v.age);
    const pLaunch = round4(clamp(odds.p, 0.0001, 0.9999));
    const ev = Math.max(1, Math.round(pLaunch * v.implied));
    const bear = Math.min(ev, Math.max(1, Math.round(pLaunch * v.bear)));
    const bull = Math.max(ev, Math.round(pLaunch * v.bull));
    const onWatchlist = watchlist.has(p.slug);
    const houseExcluded = !onWatchlist && p.tvl_usd >= snapshot.floor_usd;
    return { p, c, ...v, odds, pLaunch, ev, bear, bull, onWatchlist, houseExcluded };
  });
  scored.sort((a, b) => b.ev - a.ev || (a.p.slug < b.p.slug ? -1 : 1));
  const boot = bootstrapRanks(snapshot, universe, scored.map((s) => ({ p: s.p, age: s.age })));
  const earlyEv = scored.filter((s) => s.p.tvl_usd < snapshot.floor_usd).map((s) => s.ev).sort((a, b) => b - a);
  const earlyCut = earlyEv.length > 0 ? earlyEv[Math.floor(earlyEv.length / 4)]! : 0;
  const byCategory = new Map<string, typeof scored>();
  for (const s of scored) {
    const key = s.p.category ?? 'Uncategorised';
    const list = byCategory.get(key) ?? [];
    list.push(s);
    byCategory.set(key, list);
  }
  const rows: BoardRow[] = scored.map((s, i) => {
    const peers = byCategory.get(s.p.category ?? 'Uncategorised')!;
    const peerEv = peers.map((x) => x.ev).sort((a, b) => a - b);
    const confidence = confidenceOf(s.p, s.age, s.houseExcluded);
    const plan = farmPlan(s.p, s.implied, s.age, s.houseExcluded, s.pLaunch);
    const b = boot.get(s.p.slug)!;
    return {
      rank: i + 1,
      slug: s.p.slug,
      name: s.p.name,
      category: s.p.category,
      chains: s.p.chains,
      tvl_usd: s.p.tvl_usd,
      change_7d: s.p.change_7d,
      mcap_usd: null,
      listed_at: s.p.listed_at,
      gecko_id: null,
      symbol: null,
      token_status: 'pre-token',
      on_watchlist: s.onWatchlist,
      below_floor: s.p.tvl_usd < snapshot.floor_usd,
      house_excluded: s.houseExcluded,
      age_days: s.age,
      implied_value_usd: s.ev,
      bear_value_usd: s.bear,
      bull_value_usd: s.bull,
      conditional_value_usd: s.implied,
      p_launch: s.pLaunch,
      rank_p10: b.rankP10,
      rank_p50: b.rankP50,
      rank_p90: b.rankP90,
      p_top10: b.pTop10,
      p_top40: b.pTop40,
      ev_p10_usd: b.evP10,
      ev_p90_usd: b.evP90,
      carry: plan.carry,
      confidence,
      confidence_grade: gradeOf(confidence),
      signals: signalsOf(s.p, s.ev, s.age, s.onWatchlist, earlyCut, s.c.multiple, s.pLaunch, plan.carry.verdict),
      category_rank: peers.indexOf(s) + 1,
      category_size: peers.length,
      category_median_implied: Math.round(quantile(peerEv, 0.5)),
      model: {
        category_multiple: s.c.multiple,
        category_comps: s.c.comps,
        growth_multiplier: round4(s.growthMult),
        maturity_multiplier: round4(s.maturityMult),
        chain_multiplier: round4(s.chainMult),
        age_days: s.age,
        z: Math.round(s.odds.z * 1e6) / 1e6,
        cat_rate: s.odds.catRate,
      },
      farm_steps: plan.steps,
      farm_budget_usd: plan.budget,
    };
  });
  return { rows, cal, fit, universe, ambiguous };
}

export function liveRows(snapshot: Snapshot): LiveRow[] {
  return snapshot.protocols
    .filter((p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0)
    .sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0))
    .slice(0, 30)
    .map((p) => ({
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      mcap_usd: p.mcap_usd!,
      change_7d: p.change_7d,
      multiple: round4(p.mcap_usd! / p.tvl_usd),
    }));
}

export function buildRadar(snapshot: Snapshot): { board: BoardRow[]; radar: RadarData } {
  const { rows, cal, fit, universe, ambiguous } = buildBoard(snapshot);
  const live = liveRows(snapshot);
  const calibration = [...cal.byCategory.values()].sort((a, b) => b.comps - a.comps || (a.category < b.category ? -1 : 1));
  const bracketed = rows.filter((r) => r.rank >= r.rank_p10 && r.rank <= r.rank_p90).length;
  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model_version: MODEL_VERSION,
    formula: 'expected value = P(launch) x TVL x category multiple (live-token median mcap/TVL, shrunk) x growth x maturity x chains; P(launch) from a logistic model validated on temporal + category holdouts',
    snapshot_size: snapshot.protocols.length,
    watchlist_size: snapshot.watchlist.length,
    board_size: rows.length,
    early_size: rows.filter((r) => r.below_floor).length,
    borderline_size: rows.filter((r) => r.house_excluded).length,
    live_size: live.length,
    calibration_comps: cal.comps,
    global_median_multiple: cal.globalMedian,
    calibration,
    odds: {
      universe_n: universe.length,
      positives: universe.reduce((a, r) => a + r.y, 0),
      excluded_ambiguous: ambiguous,
      lambda: ODDS_LAMBDA,
      features: ODDS_FEATURES,
      // Full precision on purpose: the dashboard recomputes launch odds from these numbers
      // and must reproduce board.json exactly; JSON round-trips doubles losslessly.
      coef: fit.coef,
      mean: fit.mean,
      sd: fit.sd,
      age_median_log: fit.ageMedianLog,
      global_rate: round4(fit.globalRate),
    },
    validation: validateOdds(universe),
    bootstrap: { reps: BOOT_REPS, seed: BOOT_SEED },
    carry_assumptions: { alloc_share: CARRY.allocShare, pool_share_of_tvl: CARRY.poolShareOfTvl, share_cap: CARRY.shareCap, capital_apy: CARRY.capitalApy, time_rate_usd: CARRY.timeRateUsd },
    integrity: { board_hash: boardHash(rows), rank_bracket_share: round4(rows.length > 0 ? bracketed / rows.length : 0) },
    rows,
    live,
  };
  return { board: rows, radar };
}

export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot.json is not JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new SnapshotError('snapshot.json is not a JSON object');
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) throw new SnapshotError('snapshot.json has no as_of date');
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json has no source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) throw new SnapshotError('snapshot.json has no floor_usd');
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json has no protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) throw new SnapshotError('snapshot.json has no watchlist of slugs');
  const protocols = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new SnapshotError(`snapshot.json's protocol ${i} is not an object`);
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) {
      throw new SnapshotError(`snapshot.json's protocol ${i} lacks a slug, a name or a TVL`);
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return { as_of: o.as_of, source: o.source, floor_usd: o.floor_usd, protocols, watchlist: o.watchlist as string[] };
}

/** Why a board is not one the gate will take, or null. Mirrors the sealed gate's board rows. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  if (board.length < 100 || board.length > 4000) return `the board holds ${board.length} rows, outside 100..4000`;
  const slugs = new Set(board.map((r) => r.slug));
  if (slugs.size !== board.length) return 'a slug appears twice';
  const known = new Set(snapshot.protocols.map((p) => p.slug));
  for (const r of board) if (!known.has(r.slug)) return `${r.slug} is not a snapshot protocol`;
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  if (missing.length > 0) return `the board misses ${missing.length} watchlist slugs: ${missing.slice(0, 5).join(', ')}`;
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) return `rank ${i + 1} is ${ranks[i]}`;
  for (let i = 1; i < board.length; i++) if (board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) return `row ${i + 1} outranks row ${i} on implied value`;
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) return 'all rows share the same implied value';
  for (const r of board) {
    if (r.farm_steps.length < 3 || r.farm_steps.length > 12) return `${r.slug} has ${r.farm_steps.length} farm steps`;
    for (const s of r.farm_steps) if (s.trim().length < 20 || s.trim().length > 600) return `${r.slug} has a farm step of ${s.trim().length} characters`;
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0 || r.implied_value_usd > 100_000_000_000_000) return `${r.slug} has implied value ${r.implied_value_usd}`;
    if (r.bear_value_usd > r.implied_value_usd || r.bull_value_usd < r.implied_value_usd) return `${r.slug} has a scenario band that does not bracket its implied value`;
    if (!(r.p_launch > 0 && r.p_launch < 1)) return `${r.slug} has launch probability ${r.p_launch}`;
    if (Math.abs(Math.round(r.p_launch * r.conditional_value_usd) - r.implied_value_usd) > 1) return `${r.slug} EV does not equal P(launch) x conditional value`;
    if (r.rank_p10 < 1 || r.rank_p90 > board.length || r.rank_p10 > r.rank_p50 || r.rank_p50 > r.rank_p90) return `${r.slug} has a broken bootstrap rank range`;
    if (r.ev_p10_usd > r.ev_p90_usd) return `${r.slug} has an inverted bootstrap EV range`;
    if (!['farm', 'marginal', 'skip'].includes(r.carry.verdict)) return `${r.slug} has no carry verdict`;
  }
  return null;
}

export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}
