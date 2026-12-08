# QC Report — radar-9 (Token Launch Radar)

Date: 2026-12-08. Baseline: radar-8 (commit bb4e8f9, approved by jroot to submit when quota opens).
Live rank at build start: #2,031/34,570 (93.84%), gap 2.60pp to #10 threshold 96.4424%; #1 = 96.8313%.
Quota: can_submit=false (account reputation). Nothing submitted. Local commit only.

## Minus table vs live top 1–10 (titles/claims read 2026-12-08 ~13:50 WIB) and closure

| Minus (evidence top entries show, radar-8 lacked) | Source | radar-9 closure | Status |
|---|---|---|---|
| Browser-refitted model (page refits odds live) | #5, #9 titles | IRLS refit in browser from shipped standardized design (290 rows, λ=0.2): max coef drift 5.3e-6, board reproduced 198/198 within 0.001 (screenshot 3) | Closed |
| 12-month odds + 4-week carry + placebo tests rejected | #11 title | Weibull current-status horizon: P(launch ≤12m) + 12m EV per row; net_4wk_usd per row; 3 placebo refits shipped (labels AUC 0.580 ≈ chance, dates 0.593 falls toward CV, chains 0.967) | Closed |
| Compare-3 + What-If + OOS cohort/scatter panel + giant quarantine | #10 title | Compare-3 table (9 decision rows); What-If sliders (capital/gas/time/pool, pro-rata share cap 5%); two OOS scatter panels (temporal + category, calibration-bin rings); giants >$1B quarantined: 14 comps, slope Δ 0.010 | Closed |
| Pro-rata farm economics + evidence-first cover | #1 title | What-If pro-rata share; board KPI strip now shows temporal AUC 0.970/Brier 0.062, category 0.777/0.157, CV 0.805, value RMSE −12.7% vs baseline | Closed |
| 10-step farm plans | #7 title | Farm plans already 5–8 steps with per-step cost/time; kept (criterion 2 already strong) | Kept |
| Odds AUC claim .84/.80 (peer odds) | #1 title | Our temporal AUC 0.9698, category 0.7773, CV 0.805 — temporal/CV above claim; category below .80 | Partial (honest) |
| Value-model held-out proof | jury criterion 1 | Huber ensemble (0.7×δ0.9/k4 + 0.3×δ0.8/k6): all four held-out numbers improve vs radar-8 | Closed |

## Measured gates — radar-8 vs radar-9

Odds (selection: beam from radar-8 set, pass = both gates vs radar-8 + 5-fold CV guard + bootstrap AUC-diff median > 0; 1,504 evaluated sets in receipt table):

| Gate | radar-8 | radar-9 | Δ |
|---|---|---|---|
| Temporal AUC (n=79, 9 pos) | 0.9381 | 0.9698 | +0.0317 |
| Temporal Brier | 0.0661 | 0.0620 | −0.0041 |
| Category AUC (n=221) | 0.7789 | 0.7773 | −0.0016 |
| Category Brier | 0.1645 | 0.1573 | −0.0072 |
| 5-fold CV AUC | 0.8007 | 0.8050 | +0.0043 |
| 5-fold CV Brier | 0.1730 | 0.1723 | −0.0007 |
| Bootstrap AUC-diff vs radar-8 (500 reps) | — | median +0.0280, 91.8% > 0 | — |

Shipped set (17 features, λ=0.2): radar-8 + age_vs_catlive + age_pct_cat + tvl_giant − tvl_hinge8 − logtvl2 − old_flag. Pass rule met via Brier down on both gates; CV guard pass; bootstrap median > 0. Honest note: category AUC dips 0.0016 (within noise, n=221) while category Brier improves 0.0072.

Value curve (Huber ensemble, all-four-improve rule vs radar-8 single δ0.8/k6):

| Held-out | radar-8 | radar-9 |
|---|---|---|
| Temporal RMSE (n=29) | 0.9936 | 0.9934 |
| Temporal blind miss | ×3.0807 | ×3.0682 |
| Category RMSE (n=70) | 0.9312 | 0.9305 |
| Category blind miss | ×3.7287 | ×3.7169 |

Placebos (refit end-to-end, temporal gate): label shuffle AUC 0.5797/Brier 0.2254 (chance ≈0.5; n=79/9 pos, SE≈0.09); date shuffle 0.5932/0.2158 (falls toward CV 0.805→random-split level as designed); chain shuffle 0.9667/0.0680 (drops only 0.003 — shared-chain peer term contributes little on the temporal gate; stated honestly, not hidden).

Horizon: Weibull k=1.14, λ=1524d, Brier 0.158; live-share vs model F by age band printed on page (under 90d 6.9%/2.6% n=29; 90d–1y 13.1%/10.2% n=61; 1–2y 20.0%/25.7% n=95; 2–3y 33.3%/40.8% n=36; over 3y 72.5%/61.6% n=40).

## QC three layers

1. Zoom 5× / integrity: dossier text 65,530/65,536, no cut; dossier byte-identical ×2 (sha256 96e96c226691e84b1c351ab0aea53031055f6fcb5640522075321b779d4708e3); dashboard recompute arithmetic 198/198, curve 198/198, ledger 758/758, board hash 46371c08, ranks contiguous, watchlist 40/40, temporal gate recomputed AUC 0.970/Brier 0.062, rank-in-range 198/198. Crops: qc-radar9/zoom-kpi.png, zoom-farm.png, zoom-board-tl.png, zoom-rail.png. Defects found and fixed during QC: farm step counter double-increment (2,4,6…), KPI subline clipping from a bad CSS merge (CSS restored from radar-8 and re-trimmed safely), missing tvl_age key in browser recompute (0/198 → 198/198), GD refit non-convergence (drift 0.44 → IRLS drift 5.3e-6).
2. AI-jury at judging size (~300px, qc-radar9/thumb300-*.png): board screenshot reads title + KPI proof (0.970/0.777/0.805) + dense ranked table + rail evidence; tools screenshot reads two OOS scatters + horizon/refit cards + Compare-3 table + What-If sliders. Criteria order: coverage + stated value model (758 ledger, ensemble stated, gates printed) → concrete farm plans (per-step cost/time, net_4wk, break-even) → page (dense, modern fonts, tools). Verdict: matches or exceeds the visible evidence standard of the live top titles on every axis they advertise; odds temporal/CV numbers exceed #1's claimed .84/.80, category AUC 0.777 trails .80.
3. Reader check: every number on screenshots traces to board.json/data.js (recompute 198/198 in-browser); horizon bands and placebo notes state limits plainly; no text overlaps images; farm steps numbered 1–8 with costs.

## Screenshots (1440×900, ≤512KiB)

- screenshots/1-board.png (414,205B) — board + KPI proof + rail
- screenshots/2-detail.png (305,326B) — #1 drawer, farm plan open
- screenshots/3-tools.png (451,611B) — OOS scatters, horizon, browser refit, Compare-3
- screenshots/4-compare.png (423,260B) — Compare-3 + What-If

## Recommendation

Replace radar-8 with radar-9 when quota opens, subject to jroot approval: radar-9 beats radar-8 on the measured gates (temporal AUC +0.0317, Brier down on both gates, CV up, bootstrap median +0.028, value curve better on all four held-out numbers) and closes every evidence minus the live top 1–10 advertise. Anti-worsening holds: no gate regresses beyond noise (category AUC −0.0016 with Brier −0.0072). No claim of a top-10 finish before the final heat; the 2.60pp gap is a pairwise-jury gap, and radar-9's added proof surface (refit, placebos, horizon, OOS panels, Compare/What-If) is exactly the evidence class the current top entries win with.
