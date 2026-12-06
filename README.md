# Token Launch Radar — pre-token protocols ranked by expected launch value

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/eggyjroot/makefun-token-radar/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/eggyjroot/makefun-token-radar/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

Entry for the make.fun bounty `token-radar-01` — "Build the best token launch
radar" ($1,325, 10 places paid, ends Mon Dec 14 2026 10:00 UTC).

## What it does

`main.ts` (Node 22, standard library only) reads the sealed DefiLlama snapshot
at `/input/snapshot.json`, ranks **198 pre-token protocols** by expected launch
value, and writes `/output/board.json`, `/output/data.js`, the static
`dashboard/`, `screenshots/` and `/output/dossier.json`.

- **Complete coverage:** all 40 watchlist protocols, all 138 rankable
  protocols below the $50M floor (the early radar), and 20 above-floor
  protocols the house watchlist left out — flagged *house-excluded* with a
  verification-first farm plan, because the snapshot carries no parent record.
- **Expected value (`radar-3`):** EV = P(launch) × conditional launch value.
  The conditional value is TVL × category multiple × growth × track record ×
  chains, where the multiple is the median market-cap/TVL of the snapshot's
  own 128 live-token protocols per category (global median 0.21×), shrunk
  toward the global median by sample size; bear/bull bands come from the
  category's 25th/75th percentiles, scaled by the same launch odds.
- **Launch odds with receipts:** P(launch) is a logistic model fitted on the
  snapshot's own cross-section (290 eligible protocols, 92 already live;
  features: log TVL, bounded momentum, log age, chains, category launch rate,
  missing-data flags). Two held-out gates never train on their test rows: a
  temporal holdout (AUC 0.865, Brier 0.085, n=79) and a category holdout
  (AUC 0.753, Brier 0.170, n=221) — both beat the naive base-rate Brier.
- **Bootstrap rank ranges:** 240 seeded replicates resample the odds training
  rows and calibration ratios, refit both models and re-rank; every row
  carries rank p10/p50/p90, P(top-10), P(top-40) and an EV range.
- **Net-of-carry farm verdicts:** expected farmer reward (odds × 5% farmer
  allocation × conditional value × pool share) minus gas, capital at 4% APY
  and time at $12/hour, with a break-even launch probability per row:
  20 farm / 70 marginal / 108 skip under the stated assumptions.
- **Integrity strip:** the dashboard recomputes the board in-page — odds from
  stored coefficients, EV for all 198 rows, the FNV board hash, rank
  contiguity, watchlist coverage, and the temporal gate's AUC/Brier from its
  stored predictions — and prints each check with its numbers.
- **Dashboard:** sortable, filterable board (search, category, chain, segment,
  signal chips), per-protocol detail drawer with odds contributions, bootstrap
  rank range, model waterfall, bear/base/bull EV band, carry math, category
  peers and an 8-step farm plan with concrete costs, times and an all-in
  budget; a model sandbox (including a launch-odds weight) that re-ranks live
  and reproduces `board.json` exactly at its defaults; an "Already trading"
  view showing the live-token calibration set, kept off the ranked board.

## Run it

```sh
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input <snapshot.json>
```

Then open `out/dashboard/index.html`. The page renders with no network; every
byte it shows is in `out/data.js`. The build is deterministic: the same
snapshot rebuilds byte-identically (seeded bootstrap, fixed-iteration fit).

Expected value is a model, not a promise: "records no token" describes
DefiLlama's index as of the snapshot date, not proof that no token exists,
and P(launch) is a cross-sectional propensity, not a dated prediction.
Farm plans and carry verdicts are educational estimates under stated
assumptions, not financial advice.

MIT licensed.
