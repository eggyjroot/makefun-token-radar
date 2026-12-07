// Token Launch Radar model v4 ("radar-4"): one sealed DefiLlama snapshot in, one ranked board out.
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

export const MODEL_VERSION = 'radar-4';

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
  /** Hours of the farmer's time the plan asks for, and the net return per hour. */
  hours: number;
  net_per_hour_usd: number;
  /** Sensitivity: net if the farming pool is half / double the assumed 1% of TVL. */
  net_pool_half_usd: number;
  net_pool_double_usd: number;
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
    /** Implied multiple of the conditional value (conditional / TVL), for display. */
    category_multiple: number;
    category_comps: number;
    /** Size-curve terms: log10 conditional = a + b*log10(TVL) + category offset. */
    curve_a: number;
    curve_b: number;
    cat_offset: number;
    growth_multiplier: number;
    maturity_multiplier: number;
    chain_multiplier: number;
    age_days: number | null;
    /** Logistic linear predictor (6dp), the category launch rate and the peer launch rate used. */
    z: number;
    cat_rate: number;
    peer_rate: number;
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
    /** Feature-set candidates scored on both held-out gates; the shipped set is the winner. */
    candidates: { name: string; temporal_auc: number; temporal_brier: number; category_auc: number; category_brier: number; kept: boolean }[];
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
    cv5: GateMetrics & { folds: number };
    calibration: { ece: number; slope: number; intercept: number; auc_ci90: [number, number] };
  };
  value_model: {
    a: number;
    b: number;
    comps: number;
    offset_shrink_k: number;
    temporal: { n: number; baseline_rmse: number; curve_rmse: number; baseline_mae: number; curve_mae: number; baseline_blind_miss: number; curve_blind_miss: number };
    category: { n: number; baseline_rmse: number; curve_rmse: number; baseline_mae: number; curve_mae: number; baseline_blind_miss: number; curve_blind_miss: number };
    terms: { name: string; temporal_rmse: number; category_rmse: number; kept: boolean; note: string }[];
    residual_q25: number;
    residual_q75: number;
  };
  ledger: { slug: string; name: string; lane: string; reason: string; tvl_usd: number }[];
  ledger_counts: { lane: string; n: number }[];
  comps: { tvl_usd: number; mcap_usd: number; category: string | null }[];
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

// ---- Conditional value: fitted size curve ------------------------------------
//
// Conditional launch value is priced by a size curve fitted on the snapshot's own
// live-token protocols: log10(mcap) = a + b*log10(TVL) + category offset, fitted by
// Huber IRLS (a 400x outlier must not bend the curve) with category offsets shrunk
// toward zero by sample size. Candidate extra terms (the radar-3 growth / maturity /
// chain multipliers and a quadratic size term) are tested on two held-out gates —
// temporal (oldest 70% of comps by listing date train, newest 30% test) and category
// (each category with 8+ comps held out in turn) — and a term ships only if it lowers
// log-mcap RMSE on BOTH gates. The median-multiple model radar-3 shipped is scored on
// the same gates as the baseline to beat. Bear/bull bands come from the curve's own
// residual quantiles (per category, shrunk toward the global quantiles), so thin
// evidence widens the band instead of hiding it.

const OFFSET_SHRINK_K = 4;
const HUBER_DELTA = 0.5;

export interface CurveFit {
  a: number;
  b: number;
  offsets: Map<string, number>;
  comps: number;
}

function liveComps(snapshot: Snapshot): SnapshotProtocol[] {
  return snapshot.protocols.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0);
}

function huberAB(rows: SnapshotProtocol[]): { a: number; b: number } {
  let a = 0;
  let b = 1;
  for (let iter = 0; iter < 60; iter++) {
    let sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (const p of rows) {
      const x = Math.log10(p.tvl_usd);
      const y = Math.log10(p.mcap_usd!);
      const r = y - (a + b * x);
      const w = Math.abs(r) <= HUBER_DELTA ? 1 : HUBER_DELTA / Math.abs(r);
      sw += w; sx += w * x; sy += w * y; sxx += w * x * x; sxy += w * x * y;
    }
    const det = sw * sxx - sx * sx;
    if (Math.abs(det) < 1e-12) break;
    const b2 = (sw * sxy - sx * sy) / det;
    const a2 = (sy - b2 * sx) / sw;
    const moved = Math.abs(a2 - a) + Math.abs(b2 - b);
    a = a2; b = b2;
    if (moved < 1e-10) break;
  }
  return { a, b };
}

export function fitCurve(rows: SnapshotProtocol[]): CurveFit {
  const { a, b } = huberAB(rows);
  const res = new Map<string, number[]>();
  for (const p of rows) {
    const r = Math.log10(p.mcap_usd!) - (a + b * Math.log10(p.tvl_usd));
    const key = p.category ?? 'Uncategorised';
    const list = res.get(key) ?? [];
    list.push(r);
    res.set(key, list);
  }
  const offsets = new Map<string, number>();
  for (const [key, list] of res) offsets.set(key, list.reduce((x, y) => x + y, 0) / (list.length + OFFSET_SHRINK_K));
  return { a, b, offsets, comps: rows.length };
}

export function curveLogPred(fit: CurveFit, p: SnapshotProtocol): number {
  return fit.a + fit.b * Math.log10(Math.max(1, p.tvl_usd)) + (fit.offsets.get(p.category ?? 'Uncategorised') ?? 0);
}

/** radar-3's baseline: category median multiple, shrunk toward the global median. */
function baselineMultiples(rows: SnapshotProtocol[]): { mult: Map<string, number>; global: number } {
  const byCat = new Map<string, number[]>();
  const all: number[] = [];
  for (const p of rows) {
    const r = clamp(p.mcap_usd! / p.tvl_usd, RATIO_MIN, RATIO_MAX);
    all.push(r);
    const key = p.category ?? 'Uncategorised';
    const list = byCat.get(key) ?? [];
    list.push(r);
    byCat.set(key, list);
  }
  all.sort((x, y) => x - y);
  const g = quantile(all, 0.5);
  const mult = new Map<string, number>();
  for (const [key, list] of byCat) {
    list.sort((x, y) => x - y);
    mult.set(key, clamp((list.length * quantile(list, 0.5) + SHRINK_K * g) / (list.length + SHRINK_K), MULT_MIN, MULT_MAX));
  }
  return { mult, global: g };
}

function logRmse(preds: number[], ys: number[]): number {
  return Math.sqrt(preds.reduce((acc, v, i) => acc + (v - ys[i]!) * (v - ys[i]!), 0) / ys.length);
}
function logMae(preds: number[], ys: number[]): number {
  return preds.reduce((acc, v, i) => acc + Math.abs(v - ys[i]!), 0) / ys.length;
}
/** Median multiplicative miss: "blind miss x3.4" means the typical held-out guess is 3.4x off. */
function blindMiss(preds: number[], ys: number[]): number {
  const errs = preds.map((v, i) => Math.abs(v - ys[i]!)).sort((x, y) => x - y);
  return Math.pow(10, quantile(errs, 0.5));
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

type ValueTerm = 'growth' | 'maturity' | 'chains' | 'logtvl2';

function termAdjust(term: ValueTerm, p: SnapshotProtocol, asOf: string, quadCoef: number): number {
  if (term === 'growth') return Math.log10(growthMultiplier(p.change_7d));
  if (term === 'maturity') return Math.log10(maturityMultiplier(ageDays(asOf, p.listed_at)));
  if (term === 'chains') return Math.log10(chainMultiplier(p.chains));
  const x = Math.log10(Math.max(1, p.tvl_usd));
  return quadCoef * x * x;
}

function fitQuadCoef(rows: SnapshotProtocol[], fit: CurveFit): number {
  let num = 0, den = 0, mu = 0;
  const xs = rows.map((p) => Math.log10(Math.max(1, p.tvl_usd)) ** 2);
  mu = xs.reduce((a, b) => a + b, 0) / xs.length;
  rows.forEach((p, i) => {
    const r = Math.log10(p.mcap_usd!) - curveLogPred(fit, p);
    num += (xs[i]! - mu) * r;
    den += (xs[i]! - mu) * (xs[i]! - mu);
  });
  return den > 0 ? num / den : 0;
}

export interface ValueValidation {
  temporal: RadarData['value_model']['temporal'];
  category: RadarData['value_model']['category'];
  terms: RadarData['value_model']['terms'];
  keptTerms: ValueTerm[];
  quadCoef: number;
}

export function validateValue(snapshot: Snapshot): ValueValidation {
  const comps = liveComps(snapshot);
  const dated = comps.filter((p) => p.listed_at !== null).sort((x, y) => (x.listed_at! < y.listed_at! ? -1 : x.listed_at! > y.listed_at! ? 1 : x.slug < y.slug ? -1 : 1));
  const cut = Math.floor(dated.length * 0.7);
  const tTrain = dated.slice(0, cut);
  const tTest = dated.slice(cut);
  const tY = tTest.map((p) => Math.log10(p.mcap_usd!));
  const tBase = baselineMultiples(tTrain);
  const tCurve = fitCurve(tTrain);
  const tBasePred = tTest.map((p) => Math.log10(p.tvl_usd * (tBase.mult.get(p.category ?? 'Uncategorised') ?? tBase.global)));
  const tCurvePred = tTest.map((p) => curveLogPred(tCurve, p));

  const cats = new Map<string, SnapshotProtocol[]>();
  for (const p of comps) {
    const key = p.category ?? 'Uncategorised';
    const list = cats.get(key) ?? [];
    list.push(p);
    cats.set(key, list);
  }
  const cY: number[] = [];
  const cBasePred: number[] = [];
  const cCurvePred: number[] = [];
  const termPreds = new Map<ValueTerm, { t: number[]; c: number[] }>([
    ['growth', { t: [], c: [] }],
    ['maturity', { t: [], c: [] }],
    ['chains', { t: [], c: [] }],
    ['logtvl2', { t: [], c: [] }],
  ]);
  const tQuad = fitQuadCoef(tTrain, tCurve);
  for (const term of termPreds.keys()) {
    termPreds.get(term)!.t = tTest.map((p, i) => tCurvePred[i]! + termAdjust(term, p, snapshot.as_of, tQuad));
  }
  for (const [cat, list] of [...cats.entries()].sort((x, y) => (x[0] < y[0] ? -1 : 1))) {
    if (list.length < 8) continue;
    const train = comps.filter((p) => (p.category ?? 'Uncategorised') !== cat);
    const base = baselineMultiples(train);
    const curve = fitCurve(train);
    const quad = fitQuadCoef(train, curve);
    for (const p of list) {
      cY.push(Math.log10(p.mcap_usd!));
      cBasePred.push(Math.log10(p.tvl_usd * (base.mult.get(p.category ?? 'Uncategorised') ?? base.global)));
      const cp = curveLogPred(curve, p);
      cCurvePred.push(cp);
      for (const term of termPreds.keys()) termPreds.get(term)!.c.push(cp + termAdjust(term, p, snapshot.as_of, quad));
    }
  }
  const tCurveRmse = logRmse(tCurvePred, tY);
  const cCurveRmse = logRmse(cCurvePred, cY);
  const termNames: Record<ValueTerm, string> = {
    growth: '7-day growth multiplier (radar-3)',
    maturity: 'track-record / age multiplier (radar-3)',
    chains: 'chain-breadth multiplier (radar-3)',
    logtvl2: 'quadratic size term (fitted)',
  };
  const terms: RadarData['value_model']['terms'] = [];
  const keptTerms: ValueTerm[] = [];
  for (const term of ['growth', 'maturity', 'chains', 'logtvl2'] as ValueTerm[]) {
    const tRmse = logRmse(termPreds.get(term)!.t, tY);
    const cRmse = logRmse(termPreds.get(term)!.c, cY);
    const kept = tRmse < tCurveRmse && cRmse < cCurveRmse;
    if (kept) keptTerms.push(term);
    terms.push({
      name: termNames[term],
      temporal_rmse: round4(tRmse),
      category_rmse: round4(cRmse),
      kept,
      note: kept ? 'kept: lowers RMSE on both gates' : 'dropped: fails at least one held-out gate; growth and age still enter through the odds model',
    });
  }
  const fullCurve = fitCurve(comps);
  return {
    temporal: {
      n: tTest.length,
      baseline_rmse: round4(logRmse(tBasePred, tY)),
      curve_rmse: round4(tCurveRmse),
      baseline_mae: round4(logMae(tBasePred, tY)),
      curve_mae: round4(logMae(tCurvePred, tY)),
      baseline_blind_miss: round4(blindMiss(tBasePred, tY)),
      curve_blind_miss: round4(blindMiss(tCurvePred, tY)),
    },
    category: {
      n: cY.length,
      baseline_rmse: round4(logRmse(cBasePred, cY)),
      curve_rmse: round4(cCurveRmse),
      baseline_mae: round4(logMae(cBasePred, cY)),
      curve_mae: round4(logMae(cCurvePred, cY)),
      baseline_blind_miss: round4(blindMiss(cBasePred, cY)),
      curve_blind_miss: round4(blindMiss(cCurvePred, cY)),
    },
    terms,
    keptTerms,
    quadCoef: fitQuadCoef(comps, fullCurve),
  };
}

/** Residual band factors per category: shrunk residual quantiles of the full curve fit. */
function residualBands(snapshot: Snapshot, fit: CurveFit): { byCat: Map<string, { bearF: number; bullF: number; comps: number }>; q25: number; q75: number } {
  const comps = liveComps(snapshot);
  const allRes: number[] = [];
  const byCatRes = new Map<string, number[]>();
  for (const p of comps) {
    const r = Math.log10(p.mcap_usd!) - curveLogPred(fit, p);
    allRes.push(r);
    const key = p.category ?? 'Uncategorised';
    const list = byCatRes.get(key) ?? [];
    list.push(r);
    byCatRes.set(key, list);
  }
  allRes.sort((x, y) => x - y);
  const g25 = quantile(allRes, 0.25);
  const g75 = quantile(allRes, 0.75);
  const byCat = new Map<string, { bearF: number; bullF: number; comps: number }>();
  for (const [key, list] of byCatRes) {
    list.sort((x, y) => x - y);
    const n = list.length;
    const q25 = (n * quantile(list, 0.25) + 8 * g25) / (n + 8);
    const q75 = (n * quantile(list, 0.75) + 8 * g75) / (n + 8);
    byCat.set(key, {
      bearF: Math.min(Math.pow(10, q25), 0.85),
      bullF: Math.max(Math.pow(10, q75), 1.18),
      comps: n,
    });
  }
  return { byCat, q25: round4(g25), q75: round4(g75) };
}

export function condValue(p: SnapshotProtocol, asOf: string, fit: CurveFit, kept: ValueTerm[], quadCoef: number, band: { bearF: number; bullF: number }): { cond: number; bear: number; bull: number; age: number | null } {
  const age = ageDays(asOf, p.listed_at);
  let logPred = curveLogPred(fit, p);
  for (const term of kept) logPred += termAdjust(term, p, asOf, quadCoef);
  const cond = Math.max(1, Math.round(Math.pow(10, logPred)));
  return {
    cond,
    bear: Math.max(1, Math.round(cond * band.bearF)),
    bull: Math.max(cond, Math.round(cond * band.bullF)),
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

const ODDS_LAMBDA = 1.0;

/** Feature keys the odds model can use; candidate sets are scored on both gates and the winner ships. */
type OddsKey = 'logtvl' | 'mom' | 'logage' | 'chains' | 'catrate' | 'peer' | 'logage2' | 'mom_missing' | 'age_missing';
const ODDS_KEY_NAMES: Record<OddsKey, string> = {
  logtvl: 'log10 TVL',
  mom: 'momentum tanh(7d/25)',
  logage: 'log age',
  chains: 'chains',
  catrate: 'category launch rate',
  peer: 'peer launch rate (15 nearest by size/age/chains)',
  logage2: 'log age squared',
  mom_missing: '7d missing',
  age_missing: 'age missing',
};
const ODDS_CANDIDATES: { name: string; keys: OddsKey[] }[] = [
  { name: 'base (radar-3 features)', keys: ['logtvl', 'mom', 'logage', 'chains', 'catrate', 'mom_missing', 'age_missing'] },
  { name: 'base + peer launch rate', keys: ['logtvl', 'mom', 'logage', 'chains', 'catrate', 'peer', 'mom_missing', 'age_missing'] },
  { name: 'base + log age squared', keys: ['logtvl', 'mom', 'logage', 'chains', 'catrate', 'logage2', 'mom_missing', 'age_missing'] },
  { name: 'base + peer + log age squared', keys: ['logtvl', 'mom', 'logage', 'chains', 'catrate', 'peer', 'logage2', 'mom_missing', 'age_missing'] },
];

interface OddsFit {
  keys: OddsKey[];
  coef: number[]; // intercept first, then keys order
  mean: number[]; // standardisation per key (flags keep mean 0 / sd 1)
  sd: number[];
  ageMedianLog: number;
  catRates: Map<string, number>;
  globalRate: number;
  /** Training rows the peer feature reads (the full universe for the shipped fit). */
  trainRows: OddsRow[];
  peerMu: number[];
  peerSd: number[];
  peerVecs: number[][];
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

function peerVec(p: SnapshotProtocol, age: number | null): number[] {
  return [Math.log10(Math.max(1, p.tvl_usd)), age === null ? Math.log1p(365) : Math.log1p(age), Math.min(p.chains.length, 10)];
}

/** Distance-weighted launch share among the 15 nearest training protocols by size/age/chains. */
export function peerRateOf(fit: { trainRows: OddsRow[]; peerMu: number[]; peerSd: number[]; globalRate: number; peerVecs?: number[][] }, p: SnapshotProtocol, age: number | null, excludeSlug: string | null): number {
  const pv = peerVec(p, age);
  const dists: { d: number; y: number }[] = [];
  fit.trainRows.forEach((r, ri) => {
    if (excludeSlug !== null && r.p.slug === excludeSlug) return;
    const v = fit.peerVecs ? fit.peerVecs[ri]! : peerVec(r.p, r.age);
    let s = 0;
    for (let i = 0; i < 3; i++) {
      const z = (v[i]! - pv[i]!) / fit.peerSd[i]!;
      s += z * z;
    }
    dists.push({ d: Math.sqrt(s), y: r.y });
  });
  dists.sort((x, y) => x.d - y.d);
  let wsum = 0, ysum = 0;
  for (const nb of dists.slice(0, 15)) {
    const w = 1 / (1 + nb.d);
    wsum += w;
    ysum += w * nb.y;
  }
  return (ysum + 2 * fit.globalRate) / (wsum + 2);
}

function rawFeature(key: OddsKey, fit: OddsFit, p: SnapshotProtocol, age: number | null, catRate: number, peerRate: number): number {
  switch (key) {
    case 'logtvl': return Math.log10(Math.max(1, p.tvl_usd));
    case 'mom': return p.change_7d === null ? 0 : Math.tanh(p.change_7d / 25);
    case 'logage': return age === null ? fit.ageMedianLog : Math.log1p(age);
    case 'chains': return Math.min(p.chains.length, 10);
    case 'catrate': return catRate;
    case 'peer': return peerRate;
    case 'logage2': { const v = age === null ? fit.ageMedianLog : Math.log1p(age); return v * v; }
    case 'mom_missing': return p.change_7d === null ? 1 : 0;
    case 'age_missing': return age === null ? 1 : 0;
  }
}

function designRow(fit: OddsFit, p: SnapshotProtocol, age: number | null, excludeSlug: string | null): { x: number[]; catRate: number; peerRate: number } {
  const catRate = fit.catRates.get(p.category ?? 'Uncategorised') ?? fit.globalRate;
  const peerRate = fit.keys.includes('peer') ? peerRateOf(fit, p, age, excludeSlug) : 0;
  const x = [1];
  fit.keys.forEach((key, i) => {
    const raw = rawFeature(key, fit, p, age, catRate, peerRate);
    x.push(key === 'mom_missing' || key === 'age_missing' ? raw : (raw - fit.mean[i]!) / fit.sd[i]!);
  });
  return { x, catRate, peerRate };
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

export function fitOdds(rows: OddsRow[], keys: OddsKey[]): OddsFit {
  const { rates, globalRate } = catRatesOf(rows);
  const ages = rows.filter((r) => r.age !== null).map((r) => Math.log1p(r.age!)).sort((a, b) => a - b);
  const ageMedianLog = ages.length > 0 ? quantile(ages, 0.5) : Math.log1p(365);
  const vecs = rows.map((r) => peerVec(r.p, r.age));
  const peerMu: number[] = [];
  const peerSd: number[] = [];
  for (let i = 0; i < 3; i++) {
    const col = vecs.map((v) => v[i]!);
    const mu = col.reduce((a, b) => a + b, 0) / col.length;
    const va = col.reduce((a, b) => a + (b - mu) * (b - mu), 0) / col.length;
    peerMu.push(mu);
    peerSd.push(Math.sqrt(va) > 1e-9 ? Math.sqrt(va) : 1);
  }
  const fit: OddsFit = { keys, coef: [], mean: [], sd: [], ageMedianLog, catRates: rates, globalRate, trainRows: rows, peerMu, peerSd, peerVecs: vecs };
  const rawCols = keys.map((key) => rows.map((r) => rawFeature(key, fit, r.p, r.age, rates.get(r.p.category ?? 'Uncategorised') ?? globalRate, keys.includes('peer') ? peerRateOf(fit, r.p, r.age, r.p.slug) : 0)));
  keys.forEach((key, i) => {
    if (key === 'mom_missing' || key === 'age_missing') {
      fit.mean.push(0);
      fit.sd.push(1);
      return;
    }
    const col = rawCols[i]!;
    const mu = col.reduce((a, b) => a + b, 0) / col.length;
    const va = col.reduce((a, b) => a + (b - mu) * (b - mu), 0) / col.length;
    fit.mean.push(mu);
    fit.sd.push(Math.sqrt(va) > 1e-9 ? Math.sqrt(va) : 1);
  });
  const X = rows.map((_, ri) => {
    const x = [1];
    keys.forEach((key, i) => {
      const raw = rawCols[i]![ri]!;
      x.push(key === 'mom_missing' || key === 'age_missing' ? raw : (raw - fit.mean[i]!) / fit.sd[i]!);
    });
    return x;
  });
  const y = rows.map((r) => r.y);
  const dim = keys.length + 1;
  const beta = new Array(dim).fill(0);
  beta[0] = Math.log(clamp(globalRate, 0.01, 0.99) / (1 - clamp(globalRate, 0.01, 0.99)));
  for (let iter = 0; iter < 40; iter++) {
    const grad = new Array(dim).fill(0);
    const hess: number[][] = Array.from({ length: dim }, () => new Array(dim).fill(0));
    for (let i = 0; i < X.length; i++) {
      const z = X[i]!.reduce((a, xv, j) => a + xv * beta[j]!, 0);
      const pr = sigmoid(z);
      const w = Math.max(pr * (1 - pr), 1e-9);
      for (let j = 0; j < dim; j++) {
        grad[j] += X[i]![j]! * (y[i]! - pr);
        for (let k = 0; k < dim; k++) hess[j]![k] += X[i]![j]! * X[i]![k]! * w;
      }
    }
    for (let j = 1; j < dim; j++) {
      grad[j] -= ODDS_LAMBDA * beta[j]!;
      hess[j]![j] += ODDS_LAMBDA;
    }
    const step = solveLinear(hess, grad);
    let moved = 0;
    for (let j = 0; j < dim; j++) {
      beta[j] += step[j]!;
      moved = Math.max(moved, Math.abs(step[j]!));
    }
    if (moved < 1e-9) break;
  }
  fit.coef = beta;
  return fit;
}

export function predictOdds(fit: OddsFit, p: SnapshotProtocol, age: number | null): { p: number; z: number; catRate: number; peerRate: number } {
  const { x, catRate, peerRate } = designRow(fit, p, age, null);
  const z = x.reduce((a, xv, j) => a + xv * fit.coef[j]!, 0);
  return { p: sigmoid(z), z, catRate, peerRate };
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

function temporalSplit(rows: OddsRow[]): { train: OddsRow[]; test: OddsRow[]; dated: OddsRow[] } {
  const dated = rows.filter((r) => r.p.listed_at !== null).sort((a, b) => (a.p.listed_at! < b.p.listed_at! ? -1 : a.p.listed_at! > b.p.listed_at! ? 1 : a.p.slug < b.p.slug ? -1 : 1));
  const cut = Math.floor(dated.length * 0.7);
  return { train: dated.slice(0, cut), test: dated.slice(cut), dated };
}

function categoryGate(rows: OddsRow[], keys: OddsKey[]): { y: number[]; p: number[]; tested: number } {
  const cats = new Map<string, OddsRow[]>();
  for (const r of rows) {
    const key = r.p.category ?? 'Uncategorised';
    const list = cats.get(key) ?? [];
    list.push(r);
    cats.set(key, list);
  }
  const y: number[] = [];
  const p: number[] = [];
  let tested = 0;
  for (const [cat, list] of [...cats.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1))) {
    if (list.length < 8) continue;
    tested++;
    const train = rows.filter((r) => (r.p.category ?? 'Uncategorised') !== cat);
    const fit = fitOdds(train, keys);
    for (const r of list) {
      y.push(r.y);
      p.push(predictOdds(fit, r.p, r.age).p);
    }
  }
  return { y, p, tested };
}

/** Score every candidate feature set on both gates; the shipped set minimises total Brier. */
export function selectOddsKeys(rows: OddsRow[]): { keys: OddsKey[]; candidates: RadarData['odds']['candidates'] } {
  const { train, test } = temporalSplit(rows);
  const tY = test.map((r) => r.y);
  const scored = ODDS_CANDIDATES.map((cand) => {
    const tFit = fitOdds(train, cand.keys);
    const tP = test.map((r) => predictOdds(tFit, r.p, r.age).p);
    const tM = gateMetrics(tY, tP);
    const cg = categoryGate(rows, cand.keys);
    const cM = gateMetrics(cg.y, cg.p);
    return { cand, tM, cM, score: tM.brier + cM.brier };
  });
  let best = scored[0]!;
  for (const s of scored) if (s.score < best.score - 1e-12) best = s;
  return {
    keys: best.cand.keys,
    candidates: scored.map((s) => ({
      name: s.cand.name,
      temporal_auc: s.tM.auc,
      temporal_brier: s.tM.brier,
      category_auc: s.cM.auc,
      category_brier: s.cM.brier,
      kept: s === best,
    })),
  };
}

function slugHash(slug: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < slug.length; i++) {
    h ^= slug.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0) % 5;
}

export function validateOdds(rows: OddsRow[], keys: OddsKey[]): RadarData['validation'] {
  const full = fitOdds(rows, keys);
  const inPred = rows.map((r) => predictOdds(full, r.p, r.age).p);
  const inSample = gateMetrics(rows.map((r) => r.y), inPred);

  const { train: tTrain, test: tTest, dated } = temporalSplit(rows);
  const tFit = fitOdds(tTrain, keys);
  const tPred = tTest.map((r) => predictOdds(tFit, r.p, r.age).p);
  const tY = tTest.map((r) => r.y);

  const cg = categoryGate(rows, keys);

  // 5-fold cross-validation, folds by slug hash so the split is deterministic.
  const cvY: number[] = [];
  const cvP: number[] = [];
  for (let fold = 0; fold < 5; fold++) {
    const train = rows.filter((r) => slugHash(r.p.slug) !== fold);
    const test = rows.filter((r) => slugHash(r.p.slug) === fold);
    const fit = fitOdds(train, keys);
    for (const r of test) {
      cvY.push(r.y);
      cvP.push(predictOdds(fit, r.p, r.age).p);
    }
  }

  // Calibration of the temporal gate: ECE over 10 bins, logistic slope/intercept on logit(p),
  // and a bootstrap 90% interval for its AUC (resampling test rows, no refit).
  const bins10 = new Array(10).fill(0).map(() => ({ n: 0, sp: 0, sy: 0 }));
  tPred.forEach((p, i) => {
    const b = Math.min(9, Math.floor(p * 10));
    bins10[b]!.n++;
    bins10[b]!.sp += p;
    bins10[b]!.sy += tY[i]!;
  });
  const ece = bins10.reduce((acc, b) => acc + (b.n > 0 ? (b.n / tY.length) * Math.abs(b.sp / b.n - b.sy / b.n) : 0), 0);
  const logits = tPred.map((p) => Math.log(clamp(p, 1e-6, 1 - 1e-6) / (1 - clamp(p, 1e-6, 1 - 1e-6))));
  let calA = 0, calB = 1;
  for (let iter = 0; iter < 40; iter++) {
    let g0 = 0, g1 = 0, h00 = 0, h01 = 0, h11 = 0;
    logits.forEach((z, i) => {
      const pr = sigmoid(calA + calB * z);
      const w = Math.max(pr * (1 - pr), 1e-9);
      g0 += tY[i]! - pr;
      g1 += z * (tY[i]! - pr);
      h00 += w; h01 += z * w; h11 += z * z * w;
    });
    const det = h00 * h11 - h01 * h01;
    if (Math.abs(det) < 1e-12) break;
    const da = (h11 * g0 - h01 * g1) / det;
    const db = (h00 * g1 - h01 * g0) / det;
    calA += da; calB += db;
    if (Math.abs(da) + Math.abs(db) < 1e-10) break;
  }
  const rand = mulberry32(20261215);
  const aucs: number[] = [];
  for (let rep = 0; rep < 200; rep++) {
    const yb: number[] = [];
    const pb: number[] = [];
    for (let i = 0; i < tY.length; i++) {
      const j = Math.floor(rand() * tY.length);
      yb.push(tY[j]!);
      pb.push(tPred[j]!);
    }
    if (yb.reduce((a, b) => a + b, 0) > 0 && yb.reduce((a, b) => a + b, 0) < yb.length) aucs.push(gateMetrics(yb, pb).auc);
  }
  aucs.sort((x, y) => x - y);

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
      ...gateMetrics(cg.y, cg.p),
      categories_tested: cg.tested,
      predictions: { y: cg.y, p: cg.p.map(round4) },
    },
    cv5: { ...gateMetrics(cvY, cvP), folds: 5 },
    calibration: {
      ece: round4(ece),
      slope: round4(calB),
      intercept: round4(calA),
      auc_ci90: [round4(quantile(aucs, 0.05)), round4(quantile(aucs, 0.95))],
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

const BOOT_REPS = 320;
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

function bootstrapRanks(snapshot: Snapshot, universe: OddsRow[], keys: OddsKey[], kept: ValueTerm[], quadCoef: number, ranked: { p: SnapshotProtocol; age: number | null }[]): Map<string, BootResult> {
  const rand = mulberry32(BOOT_SEED);
  const comps = liveComps(snapshot);
  const ranks = new Map<string, number[]>(ranked.map((r) => [r.p.slug, []]));
  const evs = new Map<string, number[]>(ranked.map((r) => [r.p.slug, []]));
  for (let rep = 0; rep < BOOT_REPS; rep++) {
    const compSample: SnapshotProtocol[] = [];
    for (let i = 0; i < comps.length; i++) compSample.push(comps[Math.floor(rand() * comps.length)]!);
    const curve = fitCurve(compSample);
    const sample: OddsRow[] = [];
    for (let i = 0; i < universe.length; i++) sample.push(universe[Math.floor(rand() * universe.length)]!);
    const fit = fitOdds(sample, keys);
    const scored = ranked.map((r) => {
      let logPred = curveLogPred(curve, r.p);
      for (const term of kept) logPred += termAdjust(term, r.p, snapshot.as_of, quadCoef);
      const cond = Math.max(1, Math.round(Math.pow(10, logPred)));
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
  const netAt = (poolShareOfTvl: number): { net: number; gross: number; share: number } => {
    const share = Math.min(CARRY.shareCap, capital / Math.max(1, poolShareOfTvl * p.tvl_usd));
    const gross = pLaunch * CARRY.allocShare * condValue * share;
    const costs = gasPer * (3 + weeks) + (capital * CARRY.capitalApy * holdDays) / 365 + (0.5 + 0.25 * weeks) * CARRY.timeRateUsd;
    return { net: gross - costs, gross, share };
  };
  const base = netAt(CARRY.poolShareOfTvl);
  const gasCost = gasPer * (3 + weeks);
  const capitalCost = (capital * CARRY.capitalApy * holdDays) / 365;
  const hours = 0.5 + 0.25 * weeks;
  const timeCost = hours * CARRY.timeRateUsd;
  const denom = CARRY.allocShare * condValue * base.share;
  const breakeven = denom > 0 ? (gasCost + capitalCost + timeCost) / denom : 99;
  const verdict: CarryVerdict['verdict'] = base.net >= 40 ? 'farm' : base.net >= -30 ? 'marginal' : 'skip';
  return {
    capital_usd: capital,
    hold_days: holdDays,
    pool_share: round4(base.share),
    expected_gross_usd: Math.round(base.gross),
    gas_cost_usd: Math.round(gasCost),
    capital_cost_usd: Math.round(capitalCost),
    time_cost_usd: Math.round(timeCost),
    net_usd: Math.round(base.net),
    breakeven_p: round4(breakeven),
    verdict,
    verdict_label: verdict === 'farm' ? 'Farm — positive carry' : verdict === 'marginal' ? 'Marginal — farm only if already active' : 'Skip — negative carry',
    hours: round4(hours),
    net_per_hour_usd: Math.round(base.net / hours),
    net_pool_half_usd: Math.round(netAt(CARRY.poolShareOfTvl / 2).net),
    net_pool_double_usd: Math.round(netAt(CARRY.poolShareOfTvl * 2).net),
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
export function confidenceOf(p: SnapshotProtocol, age: number | null, houseExcluded: boolean, catComps: number, rankWidth: number): number {
  let score = 100;
  if (p.change_7d === null) score -= 25;
  if (p.listed_at === null) score -= 25;
  if (p.category === null) score -= 15;
  if (p.change_7d !== null && Math.abs(p.change_7d) > 30) score -= 10;
  if (age !== null && age < 30) score -= 10;
  if (houseExcluded) score -= 20;
  if (catComps < 5) score -= 10;
  else if (catComps < 10) score -= 5;
  if (rankWidth > 80) score -= 10;
  else if (rankWidth > 40) score -= 5;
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

export function farmPlan(p: SnapshotProtocol, condValue: number, age: number | null, houseExcluded: boolean, pLaunch: number, catRank: number, catSize: number, catMedianEv: number, ev: number): { steps: string[]; budget: number; carry: CarryVerdict } {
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
      cost: `$${capital} of capital (about ${(carry.pool_share * 100).toFixed(2)}% of the assumed farming pool) and ${gas.label}`,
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
      text: `Hold the position for at least ${hold} days so the activity spans more than one snapshot window, and log every transaction date in a farm sheet. Context: ${p.name} ranks #${catRank} of ${catSize} ${p.category ?? 'uncategorised'} protocols on this board; its $${Math.round(ev).toLocaleString('en-US')} expected value sits against a $${Math.round(catMedianEv).toLocaleString('en-US')} category median.`,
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
      text: `Net-of-carry verdict: ${carry.verdict_label}. At a ${Math.round(pLaunch * 100)}% modelled launch chance the plan's expected reward is about $${carry.expected_gross_usd} against $${carry.gas_cost_usd + carry.capital_cost_usd + carry.time_cost_usd} of gas, capital and time costs: net $${carry.net_usd}, about $${carry.net_per_hour_usd} per hour for ${carry.hours} hours of work. It breaks even at a ${carry.breakeven_p > 1 ? 'launch chance above 100%, so no launch chance pays at this size' : `${Math.round(carry.breakeven_p * 100)}% launch chance`}; if the farming pool is half the assumed size the net is $${carry.net_pool_half_usd}, if double $${carry.net_pool_double_usd}. Assumptions: farmers share ${Math.round(CARRY.allocShare * 100)}% of launch value, pool ${Math.round(CARRY.poolShareOfTvl * 100)}% of TVL.`,
      cost: 'nothing; this step is the decision, not a transaction',
      time: '2 minutes to decide',
    },
  ];
  return { steps: steps.map(stepText), budget, carry };
}

// ---- Board assembly ---------------------------------------------------------

export function buildBoard(snapshot: Snapshot): { rows: BoardRow[]; curve: CurveFit; valueVal: ValueValidation; fit: OddsFit; keys: OddsKey[]; candidates: RadarData['odds']['candidates']; universe: OddsRow[]; ambiguous: number } {
  const comps = liveComps(snapshot);
  const curve = fitCurve(comps);
  const valueVal = validateValue(snapshot);
  const bands = residualBands(snapshot, curve);
  const { rows: universe, ambiguous } = oddsUniverse(snapshot);
  const { keys, candidates } = selectOddsKeys(universe);
  const fit = fitOdds(universe, keys);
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
    const band = bands.byCat.get(p.category ?? 'Uncategorised') ?? { bearF: Math.min(Math.pow(10, bands.q25), 0.85), bullF: Math.max(Math.pow(10, bands.q75), 1.18), comps: 0 };
    const v = condValue(p, snapshot.as_of, curve, valueVal.keptTerms, valueVal.quadCoef, band);
    const odds = predictOdds(fit, p, v.age);
    const pLaunch = round4(clamp(odds.p, 0.0001, 0.9999));
    const ev = Math.max(1, Math.round(pLaunch * v.cond));
    const bear = Math.min(ev, Math.max(1, Math.round(pLaunch * v.bear)));
    const bull = Math.max(ev, Math.round(pLaunch * v.bull));
    const onWatchlist = watchlist.has(p.slug);
    const houseExcluded = !onWatchlist && p.tvl_usd >= snapshot.floor_usd;
    return { p, band, ...v, odds, pLaunch, ev, bear, bull, onWatchlist, houseExcluded };
  });
  scored.sort((a, b) => b.ev - a.ev || (a.p.slug < b.p.slug ? -1 : 1));
  const boot = bootstrapRanks(snapshot, universe, keys, valueVal.keptTerms, valueVal.quadCoef, scored.map((s) => ({ p: s.p, age: s.age })));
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
    const b = boot.get(s.p.slug)!;
    const confidence = confidenceOf(s.p, s.age, s.houseExcluded, s.band.comps, b.rankP90 - b.rankP10);
    const catMedian = Math.round(quantile(peerEv, 0.5));
    const plan = farmPlan(s.p, s.cond, s.age, s.houseExcluded, s.pLaunch, peers.indexOf(s) + 1, peers.length, catMedian, s.ev);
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
      conditional_value_usd: s.cond,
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
      signals: signalsOf(s.p, s.ev, s.age, s.onWatchlist, earlyCut, s.cond / Math.max(1, s.p.tvl_usd), s.pLaunch, plan.carry.verdict),
      category_rank: peers.indexOf(s) + 1,
      category_size: peers.length,
      category_median_implied: catMedian,
      model: {
        category_multiple: round4(s.cond / Math.max(1, s.p.tvl_usd)),
        category_comps: s.band.comps,
        curve_a: curve.a,
        curve_b: curve.b,
        cat_offset: curve.offsets.get(s.p.category ?? 'Uncategorised') ?? 0,
        growth_multiplier: round4(growthMultiplier(s.p.change_7d)),
        maturity_multiplier: round4(maturityMultiplier(s.age)),
        chain_multiplier: round4(chainMultiplier(s.p.chains)),
        age_days: s.age,
        z: Math.round(s.odds.z * 1e6) / 1e6,
        cat_rate: s.odds.catRate,
        peer_rate: s.odds.peerRate,
      },
      farm_steps: plan.steps,
      farm_budget_usd: plan.budget,
    };
  });
  return { rows, curve, valueVal, fit, keys, candidates, universe, ambiguous };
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

/** Every snapshot protocol in a named lane with its reason: the 758-protocol ledger. */
export function buildLedger(snapshot: Snapshot, rankedSlugs: Set<string>): RadarData['ledger'] {
  return snapshot.protocols.map((p) => {
    if (rankedSlugs.has(p.slug)) {
      return { slug: p.slug, name: p.name, lane: 'ranked', reason: 'records no token and passes the eligibility screen: ranked by expected value', tvl_usd: p.tvl_usd };
    }
    if (p.mcap_usd !== null && p.mcap_usd > 0) {
      return { slug: p.slug, name: p.name, lane: 'already-trading', reason: 'token already trades: calibration comparable for the size curve, never ranked', tvl_usd: p.tvl_usd };
    }
    if (p.category !== null && PRODUCT_CATEGORIES.has(p.category)) {
      return { slug: p.slug, name: p.name, lane: 'set-aside-product', reason: `${p.category} is a wrapped/staked/bridged product class of a token that already trades`, tvl_usd: p.tvl_usd };
    }
    if (VERSIONED.test(p.name)) {
      return { slug: p.slug, name: p.name, lane: 'set-aside-name', reason: 'versioned name: a later version of a protocol whose token record sits with the parent', tvl_usd: p.tvl_usd };
    }
    if (WRAPPED_WORD.test(p.name)) {
      return { slug: p.slug, name: p.name, lane: 'set-aside-name', reason: 'wrapped/staked product name: not a separate pre-token protocol', tvl_usd: p.tvl_usd };
    }
    if (EXCHANGE_PREFIX.test(p.name)) {
      return { slug: p.slug, name: p.name, lane: 'set-aside-name', reason: 'exchange-prefixed product: the exchange token already trades', tvl_usd: p.tvl_usd };
    }
    return { slug: p.slug, name: p.name, lane: 'set-aside-ambiguous', reason: 'partial token record (some token fields set, no market cap): cannot be shown pre-token from the snapshot', tvl_usd: p.tvl_usd };
  });
}

export function buildRadar(snapshot: Snapshot): { board: BoardRow[]; radar: RadarData } {
  const { rows, curve, valueVal, fit, keys, candidates, universe, ambiguous } = buildBoard(snapshot);
  const live = liveRows(snapshot);
  const comps = liveComps(snapshot);
  const bands = residualBands(snapshot, curve);
  const calibration: Calibration[] = [...bands.byCat.entries()]
    .map(([category, band]) => ({
      category,
      comps: band.comps,
      median_raw: null,
      multiple: round4(Math.pow(10, curve.a + (curve.offsets.get(category) ?? 0)) / Math.pow(10, 7 * curve.b)),
      bear_multiple: round4(band.bearF),
      bull_multiple: round4(band.bullF),
    }))
    .sort((a, b) => b.comps - a.comps || (a.category < b.category ? -1 : 1));
  const bracketed = rows.filter((r) => r.rank >= r.rank_p10 && r.rank <= r.rank_p90).length;
  const ledger = buildLedger(snapshot, new Set(rows.map((r) => r.slug)));
  const laneCounts = new Map<string, number>();
  for (const l of ledger) laneCounts.set(l.lane, (laneCounts.get(l.lane) ?? 0) + 1);
  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model_version: MODEL_VERSION,
    formula: 'expected value = P(launch) x conditional launch value; conditional value from a Huber size curve log10(mcap) = a + b*log10(TVL) + shrunk category offset fitted on the snapshot live-token protocols, extra terms kept only if they lower held-out RMSE on temporal + category gates; P(launch) from a logistic model (feature set selected on the same two gates) with peer launch rate',
    snapshot_size: snapshot.protocols.length,
    watchlist_size: snapshot.watchlist.length,
    board_size: rows.length,
    early_size: rows.filter((r) => r.below_floor).length,
    borderline_size: rows.filter((r) => r.house_excluded).length,
    live_size: live.length,
    calibration_comps: comps.length,
    global_median_multiple: round4(Math.pow(10, curve.a) / Math.pow(10, 7 * curve.b)),
    calibration,
    odds: {
      universe_n: universe.length,
      positives: universe.reduce((a, r) => a + r.y, 0),
      excluded_ambiguous: ambiguous,
      lambda: ODDS_LAMBDA,
      features: keys.map((k) => ODDS_KEY_NAMES[k]),
      // Full precision on purpose: the dashboard recomputes launch odds from these numbers
      // and must reproduce board.json exactly; JSON round-trips doubles losslessly.
      coef: fit.coef,
      mean: fit.mean,
      sd: fit.sd,
      age_median_log: fit.ageMedianLog,
      global_rate: round4(fit.globalRate),
      candidates,
    },
    validation: validateOdds(universe, keys),
    value_model: {
      a: round4(curve.a),
      b: round4(curve.b),
      comps: comps.length,
      offset_shrink_k: OFFSET_SHRINK_K,
      temporal: valueVal.temporal,
      category: valueVal.category,
      terms: valueVal.terms,
      residual_q25: bands.q25,
      residual_q75: bands.q75,
    },
    ledger,
    ledger_counts: [...laneCounts.entries()].map(([lane, n]) => ({ lane, n })).sort((a, b) => b.n - a.n),
    comps: comps.map((p) => ({ tvl_usd: p.tvl_usd, mcap_usd: p.mcap_usd!, category: p.category })),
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
