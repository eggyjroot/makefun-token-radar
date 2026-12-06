# Token Launch Radar — pre-token protocols ranked by implied launch value

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/eggyjroot/makefun-token-radar/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/eggyjroot/makefun-token-radar/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

Entry for the make.fun bounty `token-radar-01` — "Build the best token launch
radar" ($1,325, 10 places paid, ends Mon Dec 14 2026 10:00 UTC).

## What it does

`main.ts` (Node 22, standard library only) reads the sealed DefiLlama snapshot
at `/input/snapshot.json`, ranks **198 pre-token protocols** by implied launch
value, and writes `/output/board.json`, `/output/data.js`, the static
`dashboard/`, `screenshots/` and `/output/dossier.json`.

- **Complete coverage:** all 40 watchlist protocols, all 138 rankable
  protocols below the $50M floor (the early radar), and 20 above-floor
  protocols the house watchlist left out — flagged *house-excluded* with a
  verification-first farm plan, because the snapshot carries no parent record.
- **Calibrated model (`radar-2`):** implied value = TVL × category multiple ×
  growth × track record × chains. The multiple is the median market-cap/TVL of
  the snapshot's own 128 live-token protocols per category (global median
  0.21×), shrunk toward the global median by sample size — a lender and a
  basis-trading venue are not priced with the same ruler. Bear/bull bands come
  from the category's 25th/75th percentiles. Growth spikes are discounted;
  the track-record factor rises for three years, then decays gently.
- **Dashboard:** sortable, filterable board (search, category, chain, segment,
  signal chips), per-protocol detail drawer with the model waterfall,
  bear/base/bull band, category peers and a 7-step farm plan with concrete
  costs, times and an all-in budget; a model sandbox that re-ranks live and
  reproduces `board.json` exactly at its defaults; an "Already trading" view
  showing the live-token calibration set, kept off the ranked board.

## Run it

```sh
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input <snapshot.json>
```

Then open `out/dashboard/index.html`. The page renders with no network; every
byte it shows is in `out/data.js`.

Implied value is a model, not a promise: "records no token" describes
DefiLlama's index as of the snapshot date, not proof that no token exists.
Farm plans are educational steps with estimated costs, not financial advice.

MIT licensed.
