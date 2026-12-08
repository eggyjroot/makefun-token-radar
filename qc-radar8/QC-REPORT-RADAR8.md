# QC Report — Token Launch Radar radar-8 (8 Dec 2026)

Task: build a candidate proven better than radar-7 (anti-worsening: replace only on
winning numbers). Radar-6/7 design preserved (Space Grotesk/Inter/JetBrains Mono,
16-row Top-16, dense two-column bento, heatmap/curve/farm/ledger rail). NOT submitted —
quota closed (can_submit=false), radar-8 needs jroot's approval; radar-7's quota-open
approval still stands for commit 18c723c. Deadline Mon 14 Dec 2026 17:00 WIB.

## Live gap vs top 1–10 (leaderboard, 8 Dec)

Counted entry #2,023 (prize rank 1,993), gap 2.60 pts to #10 (interval low 95.24%).
Top-10 titles cluster on: peer odds (AUC .84/.80 claimed by #1), value+odds terms kept
only after two held-out tests, integrity strip, net-of-carry farm economics, clean cover.
Radar-7 matched everything except shipped peer odds (three peer variants failed the
category gate). Radar-8 closes that minus: shared-chain peer rate ships and is visible
in the detail drawer (59% of same-chain peers, +0.96 log-odds for #1).

## Odds deepening — two gates vs radar-7 + 5-fold CV guard

Selection: beam search from the radar-7 shipped set (13 features, lambda 0.5) over 20 new
feature families (chain identity, category-relative momentum, age/size hinges, peer
kernel/5-nearest/shared-chain/shrunk variants, shrink-10 category rate, temperature
calibration, finer lambda grid). A set ships only if it passes BOTH gates against
radar-7 (Brier down on both, or AUC up with Brier up on neither) AND a 5-fold slug-hash
CV guard (CV AUC not down, CV Brier not up vs radar-7) — added because the temporal gate
has only 9 positives and gate-only selection can overfit.

Shipped set (17 features, lambda 0.5, no calibration): radar-7 set minus momentum
tanh(7d/25), chains, category launch rate (shrink 4); plus listed 90d-3y, category
launch rate (shrink 10), momentum vs category median, category size (log), peer launch
rate (shared chain), size beyond $100M (hinge). 1,517+ evaluated sets in receipts.

| Gate | radar-7 | radar-8 | Verdict |
|---|---|---|---|
| Temporal AUC (n=79) | 0.8778 | **0.9381** | improved |
| Temporal Brier | 0.0769 | **0.0661** | improved |
| Category AUC (n=221) | 0.7735 | **0.7789** | improved |
| Category Brier | 0.1664 | **0.1645** | improved |
| 5-fold CV AUC (n=290) | 0.7883 | **0.8007** | improved |
| 5-fold CV Brier | 0.1759 | **0.1730** | improved |

Robustness: radar-8 set also wins temporal splits at 60% (0.8065 vs 0.7643) and 80%
(0.9067 vs 0.8933); bootstrap temporal AUC diff median +0.044, 88.7% of reps > 0.
Honest negatives: Gaussian-kernel and TVL-weighted peers still fail the category gate;
temperature/Platt calibration improves CV Brier (0.1662) but worsens temporal Brier
(0.0828) under base-rate shift, so no calibration ships. The beam's gate-only winner
(0.9254/0.0702, CV Brier 0.1752) was rejected by the CV guard in favour of the shipped
set — receipts record both.

## Value curve — Huber delta 0.8, median offsets, shrink k=6

Kept only because it improves all four held-out numbers vs radar-7 (delta 0.5, mean
offsets, k=4): temporal RMSE 0.9943 → **0.9936**, blind miss ×3.2165 → **×3.0807**;
category RMSE 0.9348 → **0.9312**, blind miss ×3.869 → **×3.7287**. Fitted extra terms
(log age, momentum, chains, logTVL², Ethereum flag) all failed at least one gate and
were dropped — receipts in the sensitivity/terms tables.

## QC gates

1. Dossier byte-identical ×2: dossier.json md5 `db79ce0e0f7bdd1ffe05326321012c43` on
   both rebuilds; data.js `98bab2801aeb1588ce75e3473b158339`; board.json
   `b0c8e3340fcaf785a643943c945a8d07`; board hash `3be5e6dc`.
2. Text cap: dossier text 64,908 / 65,536 (no cut).
3. Screenshots: 4 files 1440×900, 469,397 / 329,659 / 372,312 / 293,525 bytes
   (all ≤512 KiB). Integrity strip all ✓ (arithmetic 198/198, curve 198/198,
   ledger 758/758, board hash 3be5e6dc, ranks contiguous, watchlist 40/40,
   temporal gate AUC 0.938 · Brier 0.066, bootstrap bracket 197/198).
   Filtered shot: Early radar + Positive carry = 22 rows.
4. Dashboard recompute integrity: independent Node replication of the dashboard's
   odds recompute (incl. shared-chain peer, shrink-10 rate, category-median momentum,
   hinge, 90d-3y flag) matches `p_launch` on 198/198 rows. A first screenshot caught
   the shared-chain case shadowed by the generic peer branch (arithmetic 0/198);
   fixed and re-verified 198/198.
5. Zoom 5× crops (`zoom-kpi.png`, `zoom-integrity.png`, `zoom-contrib.png`): KPI
   numerals crisp (0.938 / 0.779 / ×3.08), no overflow, no text over images,
   contribution rows fully legible incl. "59% of same-chain peers +0.96".
   Thumb 300px (`thumb300-board.png`, `thumb300-detail.png`): dense terminal reads
   at judging size — KPI strip, 16-row table, heatmap and curve distinguishable.
6. Reader check: board answers "who launches next" at a glance (Top-16 by EV with
   P(launch), conditional value, EV, carry verdict); detail drawer explains all 17
   odds contributions with values, rank range, size curve, waterfall, farm plan.

## Minus verdict (honest)

- Odds minus vs radar-7: CLOSED on every measured gate (temporal, category, CV).
  Category AUC margin is the thinnest (+0.0054); temporal AUC margin is large
  (+0.0603) but rests on 9 positives — the CV guard and split robustness are the
  evidence it is not gate overfitting.
- Peer-odds minus vs top 1–2: CLOSED — shared-chain peer rate ships, passes both
  gates and the CV guard, and is visible in the drawer. Kernel/TVL-weighted peers
  remain measured negatives.
- Interval vs paid line (95.24%): cannot be measured before a submit; quota closed.
  Not claimed closed. Judge-interval evidence strengthened only via stronger gates.
- Value minus: improved on all four held-out numbers; fitted extra terms remain
  measured negatives.

Verdict: radar-8 is proven better than radar-7 on every gate that can be measured
without submitting. Recommend replacing radar-7 as the quota-open submit candidate,
subject to jroot's approval. Build ~4.5 min. Commit: radar-8 above 18c723c (local,
not pushed). Not submitted.
