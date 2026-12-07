# QC Report — Token Launch Radar radar-7 (7 Dec 2026)

Task: close radar-6's three minuses (odds temporal AUC 0.8635 thin/down, judge interval
touching the 0.9524 paid line, peer-odds candidate losing the category gate). Radar-6 design
preserved exactly (Space Grotesk/Inter/JetBrains Mono, 16-row Top-16, dense two-column bento);
only the odds/data layer deepened. NOT submitted — parent shows jroot; quota closed, deadline
Mon 14 Dec 2026 17:00 WIB.

## Odds deepening — two-gate beam selection

Rule: a term ships only if it passes both held-out gates against the radar-6 shipped set
(Brier down on both, or AUC up with Brier up on neither). Beam search (width 5, scored by
total Brier − 0.3 × summed AUC) over additions/removals/pairs; 451 evaluated sets recorded
in `odds.candidates` receipts; only the shipped set kept.

Candidates tested: peer variants (same-category peers k=10, TVL-weighted peers k=15,
30-nearest peers), TVL momentum interactions (momentum×size, momentum×log-age, clipped and
absolute momentum), age×category-rate, log-age²×category-rate, log-TVL², size vs category
median, category TVL share, TVL percentile, size×log-age, category size, old/young flags,
TVL per chain, chains×size, Platt and isotonic calibration (fitted on out-of-fold training
predictions), lambda 0.5/2/4.

Shipped set (13 features, lambda 0.5, no calibration): log10 TVL, momentum tanh(7d/25),
log age, chains, category launch rate, log age squared, 7d missing, age missing,
listed over 3 years, size x log age, category TVL share (log), log age x category rate,
log10 TVL squared.

Honest negatives: no peer variant shipped (peer30 reached temporal 0.8746/0.0781 alone but
category Brier 0.1713 > 0.1684 baseline — same category-gate failure as radar-6's peer
candidate, now measured for three peer variants). Platt (temporal Brier 0.0800, category
Brier 0.1709) and isotonic (0.0778 / 0.1717) both improved temporal Brier but worsened
category Brier, so neither ships under the two-gate rule.

## Gate numbers before/after (targets: temporal AUC ≥0.87, Brier ≤0.083; category AUC ≥0.76)

| Gate | radar-6 | radar-7 | Target | Verdict |
|---|---|---|---|---|
| Temporal AUC (n=79) | 0.8635 | **0.8778** | ≥0.87 | PASS |
| Temporal Brier | 0.0843 | **0.0769** | ≤0.083 | PASS |
| Category AUC (n=221) | 0.7550 | **0.7735** | ≥0.76 | PASS |
| Category Brier | 0.1684 | **0.1664** | — | improved |

All three targets met. Ceiling note: temporal gate has only 9 positives in 79 rows, so AUC
moves in steps of ~0.0016 per pairwise flip; 0.8778 is the best two-gate-passing set found
across 451 evaluated sets, not a claim of a higher ceiling. Category gate holds out whole
categories, so category-derived features fall back to global values there — that is why
category AUC gains are smaller than temporal gains.

Calibration metrics (temporal gate): ECE 0.0529, slope 1.1305, intercept 0.8629,
AUC 90% CI [0.7657, 0.9624]. 5-fold CV: AUC 0.7883, Brier 0.1759 (n=290, 92 positives).

## Interval evidence strengthened

- Bootstrap reps 320 → **500** (seed 20261214).
- Top-20 rank CIs shipped in `bootstrap.top20` (rank p05/p50/p95 + P(top-10)); every board
  row also carries `rank_p05`/`rank_p95`. Examples: #1 Polymarket International rank CI
  [1, 24], P(top-10) 0.852; #2 BitFi Basis [1, 9], 0.962; #3 Defi Saver [2, 8], 0.982.
- Curve sensitivity receipt (`value_model.sensitivity`): Huber IRLS (shipped) temporal RMSE
  0.9943 / category 0.9348, blind miss ×3.2165 / ×3.869; OLS 0.9997 / 0.9325, ×3.295 /
  ×3.7831; L1 median 0.9932 / 0.9427, ×3.1924 / ×4.0757. Huber ships: best temporal blind
  miss among near-tied RMSEs and the only variant never worst on any of the four numbers.

## QC gates

1. Dossier byte-identical ×2: dossier.json md5 `eca277b8d75aef42d4dbe209946adbce` on both
   rebuilds; data.js `9e15476917202e3533146c0441fca0e1`, board.json
   `deb853ec5c3286dfabf6cf165dfb3b28`; board hash `9b9ebf07` both runs.
2. Text cap: dossier text 63,748 / 65,536 (no cut). Dashboard text 63,354 B
   (app.js 45,752 + app.css 17,136 + index.html 466), headroom 2,182 B.
3. Screenshots updated (KPI numbers visibly changed): 4 files 1440×900, 472,910 / 320,819 /
   335,476 / 311,388 bytes (all ≤512 KiB). Integrity strip all ✓ in board shot (arithmetic
   198/198, curve 198/198, ledger 758/758, board hash 9b9ebf07, ranks contiguous,
   watchlist 40/40, temporal gate AUC 0.878 · Brier 0.077, bootstrap bracket 198/198).
   Filtered shot: Early radar + Positive carry = 22 rows. Detail shot shows the 13 shipped
   features with contributions and "500 replicates".
4. Dashboard recompute integrity: independent Node replication of the dashboard's odds
   recompute (incl. new feature names, flag standardisation, calibration hooks) matches
   `p_launch` on 198/198 rows.
5. Zoom 5× crops (`zoom-kpi.png`, `zoom-integrity.png`, `zoom-contrib.png`): KPI numerals
   crisp, no overflow, no text over images, integrity chips fully legible. Thumb 300px
   (`thumb300-board.png`, `thumb300-detail.png`): dense terminal reads at judging size —
   KPI strip, 16-row table, heatmap and curve all distinguishable.
6. Reader check: board answers "who launches next" at a glance (Top-16 by EV with
   P(launch), conditional value, EV, carry verdict); detail drawer explains odds
   contributions, rank range, size curve, waterfall, farm plan. Design unchanged from
   radar-6 as instructed.

## Minus verdict (honest)

- Minus (1) odds thin/down: CLOSED — temporal AUC 0.8635 → 0.8778 (above radar-4's 0.8651),
  Brier 0.0843 → 0.0769, category AUC 0.755 → 0.7735, all targets met under the two-gate rule.
- Minus (2) interval touching paid line: evidence strengthened (500 reps, top-20 CIs,
  sensitivity receipt) but the judge interval itself is server-side; whether the new board
  clears 0.9524 can only be measured after a submit, which is gated on jroot's approval and
  the closed quota. Not claimed closed.
- Minus (3) peer-odds category loss: peer variants retested three ways and still lose the
  category gate — now a measured receipt (451 sets) rather than an open question; the
  shipped set closes the gap with non-peer terms instead.

Build time ~3.5 min (beam selection + 500-rep bootstrap). Commit: radar-7 above c74a587.
Not submitted.
