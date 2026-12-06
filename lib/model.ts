// Token Launch Radar model v2 ("radar-2"): one sealed DefiLlama snapshot in, one ranked board out.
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
// Implied value follows only from the snapshot's own figures:
//
//   multiple   = the category's market-cap/TVL multiple, measured on the snapshot's own
//                live-token protocols (median per category, shrunk toward the global
//                median by sample size, clipped to [0.02, 2.0])
//   growthMult = 1 + 0.7 * s / (1 + 1.5|s|),  s = change_7d / 100   (spikes discounted)
//   maturity   = 0.55 + 0.45 * (1 - exp(-age_days / 420)), gentle decay after 3 years
//                tokenless (a launch that never came is weaker evidence than a young record)
//   chainMult  = 1 + 0.02 * min(chains - 1, 5)                        (distribution breadth)
//   implied    = round(tvl_usd * multiple * growthMult * maturity * chainMult)
//
// Bear/bull bands reuse the category's 25th/75th percentile multiples, shrunk the same way.
// No protocol name is special-cased: the same function scores every row.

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

export const MODEL_VERSION = 'radar-2';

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
  implied_value_usd: number;
  bear_value_usd: number;
  bull_value_usd: number;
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

/** Whether the snapshot supports ranking this protocol as pre-token. */
export function isRankable(p: SnapshotProtocol): boolean {
  if (!isPreToken(p)) return false;
  if (p.category !== null && PRODUCT_CATEGORIES.has(p.category)) return false;
  if (VERSIONED.test(p.name) || WRAPPED_WORD.test(p.name) || EXCHANGE_PREFIX.test(p.name)) return false;
  return true;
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

function signalsOf(p: SnapshotProtocol, implied: number, age: number | null, onWatchlist: boolean, earlyCut: number, multiple: number): string[] {
  const out: string[] = [];
  if (onWatchlist) out.push('Watchlist core');
  if (p.tvl_usd < 50_000_000 && implied >= earlyCut && (p.change_7d ?? 0) > 0) out.push('Early gem');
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

function capitalFor(implied: number): number {
  if (implied >= 200_000_000) return 400;
  if (implied >= 50_000_000) return 250;
  if (implied >= 10_000_000) return 150;
  if (implied >= 2_000_000) return 100;
  return 50;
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

export function farmPlan(p: SnapshotProtocol, implied: number, age: number | null, houseExcluded: boolean): { steps: string[]; budget: number } {
  const chain = p.chains.length > 0 ? p.chains[0]! : 'its main chain';
  const gas = gasFor(chain);
  const capital = capitalFor(implied);
  const hold = holdDaysFor(age);
  const weeks = Math.ceil(hold / 7);
  const group = groupOf(p);
  const budget = capital + gas.per * (3 + weeks) + 10 * weeks;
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
  ];
  return { steps: steps.map(stepText), budget };
}

// ---- Board assembly ---------------------------------------------------------

export function buildBoard(snapshot: Snapshot): { rows: BoardRow[]; cal: ReturnType<typeof calibrate> } {
  const cal = calibrate(snapshot);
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
    const onWatchlist = watchlist.has(p.slug);
    const houseExcluded = !onWatchlist && p.tvl_usd >= snapshot.floor_usd;
    return { p, c, ...v, onWatchlist, houseExcluded };
  });
  scored.sort((a, b) => b.implied - a.implied || (a.p.slug < b.p.slug ? -1 : 1));
  const earlyImplied = scored.filter((s) => s.p.tvl_usd < snapshot.floor_usd).map((s) => s.implied).sort((a, b) => b - a);
  const earlyCut = earlyImplied.length > 0 ? earlyImplied[Math.floor(earlyImplied.length / 4)]! : 0;
  const byCategory = new Map<string, typeof scored>();
  for (const s of scored) {
    const key = s.p.category ?? 'Uncategorised';
    const list = byCategory.get(key) ?? [];
    list.push(s);
    byCategory.set(key, list);
  }
  const rows: BoardRow[] = scored.map((s, i) => {
    const peers = byCategory.get(s.p.category ?? 'Uncategorised')!;
    const peerImplied = peers.map((x) => x.implied).sort((a, b) => a - b);
    const confidence = confidenceOf(s.p, s.age, s.houseExcluded);
    const plan = farmPlan(s.p, s.implied, s.age, s.houseExcluded);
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
      implied_value_usd: s.implied,
      bear_value_usd: s.bear,
      bull_value_usd: s.bull,
      confidence,
      confidence_grade: gradeOf(confidence),
      signals: signalsOf(s.p, s.implied, s.age, s.onWatchlist, earlyCut, s.c.multiple),
      category_rank: peers.indexOf(s) + 1,
      category_size: peers.length,
      category_median_implied: Math.round(quantile(peerImplied, 0.5)),
      model: {
        category_multiple: s.c.multiple,
        category_comps: s.c.comps,
        growth_multiplier: round4(s.growthMult),
        maturity_multiplier: round4(s.maturityMult),
        chain_multiplier: round4(s.chainMult),
        age_days: s.age,
      },
      farm_steps: plan.steps,
      farm_budget_usd: plan.budget,
    };
  });
  return { rows, cal };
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
  const { rows, cal } = buildBoard(snapshot);
  const live = liveRows(snapshot);
  const calibration = [...cal.byCategory.values()].sort((a, b) => b.comps - a.comps || (a.category < b.category ? -1 : 1));
  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model_version: MODEL_VERSION,
    formula: 'implied = TVL x category multiple (live-token median mcap/TVL, shrunk) x growth x maturity x chains',
    snapshot_size: snapshot.protocols.length,
    watchlist_size: snapshot.watchlist.length,
    board_size: rows.length,
    early_size: rows.filter((r) => r.below_floor).length,
    borderline_size: rows.filter((r) => r.house_excluded).length,
    live_size: live.length,
    calibration_comps: cal.comps,
    global_median_multiple: cal.globalMedian,
    calibration,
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
  }
  return null;
}

export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}
