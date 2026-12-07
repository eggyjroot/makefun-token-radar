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
- **Expected value (`radar-4`):** EV = P(launch) × conditional launch value.
  The conditional value comes from a Huber size curve fitted on the snapshot's
  128 live-token protocols — `log10(market cap) = 2.9925 + 0.5288·log10(TVL)`
  plus a per-category offset shrunk by sample size (k=4) — replacing radar-3's
  hand-set growth / track-record / chain multipliers. Every candidate value
  term (the three radar-3 multipliers and a fitted quadratic) was tested on
  two held-out gates and dropped for failing at least one; the receipts ship
  in the data. Held out, the curve cuts the blind miss from ×5.00 to ×3.22
  (temporal, n=29; RMSE 1.138 → 0.994) and from ×4.49 to ×3.87 (category,
  n=70; RMSE 0.943 → 0.935) against the median-multiple baseline. Bear/bull
  bands come from the curve's residual quartiles.
- **Launch odds with receipts:** P(launch) is a logistic model fitted on the
  snapshot's own cross-section (290 eligible protocols, 92 already live).
  Four feature sets were raced on the same two held-out gates and the winner
  picked by total Brier: base + log-age² (temporal AUC 0.864, Brier 0.084,
  n=79; category AUC 0.755, Brier 0.168, n=221). The peer-rate variant won
  the temporal gate but lost the category gate (Brier 0.174), so it was not
  shipped — the full candidate table, 5-fold CV, calibration slope/ECE and a
  bootstrap AUC interval ship in the methodology view.
- **Bootstrap rank ranges:** 320 seeded replicates resample the live-token
  comparables (refitting the size curve) and the odds training rows, then
  re-rank; every row carries rank p10/p50/p90, P(top-10), P(top-40) and an
  EV range. Confidence grades are penalized for thin category comparable
  sets and wide bootstrap rank ranges.
- **758-protocol ledger:** every snapshot protocol is laned with a reason —
  198 ranked, 128 already trading (the calibration set), 199 product-class
  set aside, 152 ambiguous-record set aside, 81 name-screened set aside —
  and the ledger is browsable in the dashboard.
- **Net-of-carry farm verdicts:** expected farmer reward (odds × 5% farmer
  allocation × conditional value × pool share) minus gas, capital at 4% APY
  and time at $12/hour, with a break-even launch probability, a net-per-hour
  figure and pool-size sensitivity (half / double) per row:
  28 farm / 71 marginal / 99 skip under the stated assumptions. Farm plans
  carry per-protocol context: category rank, category-median EV, the plan's
  share of the assumed farming pool, and the per-hour verdict.
- **Integrity strip:** the dashboard recomputes the board in-page — odds from
  stored coefficients, EV and the size curve for all 198 rows, ledger
  completeness (758/758), the FNV board hash, rank contiguity, watchlist
  coverage, and the temporal gate's AUC/Brier from its stored predictions —
  and prints each check with its numbers.
- **Dashboard:** a calm Top-10 table under the header, then the sortable,
  filterable board (search, category, chain, segment, signal chips);
  per-protocol detail drawer with odds contributions, bootstrap rank range,
  a size-curve scatter plotting the protocol against all 128 live-token
  comparables, model waterfall, bear/base/bull EV band, carry math, category
  peers and an 8-step farm plan with concrete costs, times and an all-in
  budget; a model sandbox (category-offset weight, value scale, launch-odds
  weight) that re-ranks live and reproduces `board.json` exactly at its
  defaults; "Already trading" and 758-ledger views.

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
