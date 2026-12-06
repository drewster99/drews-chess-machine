# 2026-11-30 — Engram feature-set frequencies, first pass (3×3 family)

**Question:** how often do the 3×3-family Engram keys recur in what training actually sees, and how many distinct patterns carry most of the lookups? Plan and decisions: `documentation/plans-active/ENGRAM_FEATURE_FREQUENCY_PLAN.md`. Report: `run-16m-heldout/report.html` (artifact https://claude.ai/artifact/RXuNQKqffza3YY7B2JVj92; table sizing `run-64m-capacity/report.html`, artifact https://claude.ai/artifact/N2jfaS2Le4m6CTiMG1BZjB; earlier: `run-16m/report.html`, `run-1m-3m/report.html`).

## Setup

- Positions: R-mxrv's own training batches (parameters `../20261201-mxrv-5x3x3-elite/parameters.json`, seed 7039237889981393104, model 20261201-3-MxRV for the basic25 encoding), elite corpus op24Gp from game 0. One run, checkpoints at 1,000,000 and 3,000,000 positions (the 3M counts continue the 1M ones).
- **Equivalence:** the run's batch hashes at trainer steps 100–700 equal R-mxrv's `[BATCH-HASH]` lines (`dcm_log_20261130-221309.txt`), so the counted positions are exactly the positions R-mxrv trained on (repeats included: each position is drawn ~2× at replay ratio 0.48).
- Build: frozen DCM-2706-fec5a966. 733 batches; 81,507 games / 6,746,337 positions fed; 90 s, 7.0 GB peak.
- Unit tests `EngramFeatureKeyTests`: 8/8 passed (`xcodebuild -only-testing`, 2026-11-30).

## Results

| variant | positions | distinct | singletons (share of lookups) | lookups on patterns ≥ 100× | patterns for 90 % |
|---|---:|---:|---:|---:|---:|
| 3×3 patch | 1M | 1,087,320 | 0.62 % | 89.2 % | 44,447 |
| | 3M | 1,875,905 | 0.33 % | 93.3 % | 44,378 |
| 3×3 + rank | 1M | 1,610,294 | 0.98 % | 85.6 % | 89,085 |
| | 3M | 2,907,458 | 0.55 % | 90.6 % | 89,649 |
| 3×3 + file | 1M | 1,878,253 | 1.16 % | 83.8 % | 122,131 |
| | 3M | 3,440,951 | 0.66 % | 89.3 % | 123,578 |
| 3×3 + square | 1M | 2,559,096 | 1.66 % | 80.0 % | 228,433 |
| | 3M | 4,888,018 | 1.00 % | 86.1 % | 236,846 |

Growth 1M → 3M, patterns seen ≥ k times at 3M (and how many the 1M count had not seen at all):

| variant | k = 2 | k = 10 | k = 100 |
|---|---:|---:|---:|
| 3×3 patch | 1,239,316 (361,104 new) | 396,789 (7,471 new) | 84,815 (0 new) |
| 3×3 + rank | 1,847,554 (584,999 new) | 524,690 (11,647 new) | 100,841 (0 new) |
| 3×3 + file | 2,169,331 (707,876 new) | 591,931 (14,626 new) | 108,104 (0 new) |
| 3×3 + square | 2,969,423 (1,038,182 new) | 724,130 (20,316 new) | 118,903 (0 new) |

- Every variant passes the plan's starting keep rule (≥ ~50 % of lookups on patterns seen ≥ 100×) by a wide margin, and singletons carry ≤ 1.7 % of lookups (rule: drop above ~30 %).
- The table-sizing curve is stable: the patterns needed for 90 % of lookups barely move from 1M to 3M (44k → 44k for the plain patch, 228k → 237k for + square). Distinct counts keep growing (about 1.7–1.9× for 3× the positions), but the growth is in rare patterns: no pattern seen ≥ 100× at 3M was unseen at 1M.
- Most frequent patterns are edge windows on empty middle ranks (e.g. the a-file and h-file at ranks 3–4), then home-rank pawn structures.

## Second pass: relevance measures (`run-1m-3m-relevance/`, 2026-12-01)

Same inputs and positions (batch hashes identical to the first run; frequency CSVs identical), build DCM-2716-0e4d1151, 284 s, 13.2 GB peak. Pass 2 replays the batches for the move signal and matched pass 1's hashes. Unit tests `EngramFeatureKeyTests`: 15/15 passed. Plan: "Second pass" in the plan doc.

At 3M positions, patterns seen ≥ 100×:

| variant | eligible patterns | share of lookups | mean \|score deviation\| | move involvement | H(move) bits | H(move \| pattern) bits | information bits |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3×3 patch | 84,815 | 93.3 % | 0.0198 | 18.2 % | 6.704 | 3.119 | 3.585 |
| 3×3 + rank | 100,841 | 90.6 % | 0.0214 | 17.7 % | 6.661 | 3.010 | 3.651 |
| 3×3 + file | 108,104 | 89.3 % | 0.0209 | 17.5 % | 6.649 | 2.951 | 3.698 |
| 3×3 + square | 118,903 | 86.1 % | 0.0221 | 16.9 % | 6.603 | 2.844 | 3.759 |

- **Non-trivial frequency:** 72.9 % of lookups land on windows with ≥ 2 pieces; the top of that list is home-rank pawn groups.
- **Outcome signal:** baseline score 0.503. Frequent patterns move the expected score by about 0.02 on average (occurrence-weighted); the strongest by deviation ÷ (σ/√n) are the mover's advanced pawns (+0.04 to +0.05) and the opponent's advanced pawns (−0.04); rarer ones with the mover's queen deep in the opponent's half reach +0.09 to +0.10. Lookups within a game are correlated, so the ratio ranks, not tests.
- **Move signal:** a pattern roughly halves the entropy of the involved move (6.7 → 2.8–3.1 bits, 3.6–3.8 bits of information); position info adds little (+0.17 bits from patch to +square). The most predictable patterns (100 % one move) are recaptures: the opponent's queen next to the mover's pieces, taken every time.
- **Co-occurrence lift (+square):** the top patterns (lift 8,000–19,000×) are queenside-castled clusters (king c1, rook d1, queen and knights beside them; the same for the opponent on c8/d8) and dense minor-piece clusters in the centre, each seen only 100–260 times. Lift multiplies nine square frequencies, so it favours dense, rare windows; it picks out coherent structures, not common ones.

### v2 (`run-1m-3m-relevance-v2/`, build DCM-2722-fa3b2129, 250 s)

Same batches (hashes identical). Adds signed outcome measures and lift for all four variants, ranked by n × log₂(lift).

| variant (3M) | winning lookups (≥ +0.05) | losing lookups (≤ −0.05) | average gain | average loss |
|---|---:|---:|---:|---:|
| 3×3 patch | 3.6 % | 3.4 % | +0.0193 | −0.0203 |
| 3×3 + rank | 4.6 % | 4.2 % | +0.0225 | −0.0204 |
| 3×3 + file | 4.7 % | 4.0 % | +0.0202 | −0.0216 |
| 3×3 + square | 5.0 % | 4.5 % | +0.0230 | −0.0214 |

- Winning and losing patterns are close to symmetric, as expected in the side-to-move frame.
- Lift ranked by n × log₂(lift): for the plain patch the top is still empty windows (empty squares cluster more than independence predicts, lift 2–8, but they are very common); for `+square` it is unmoved home-corner structures (pawn row over the back-rank pieces, lift 70–830). The pure-lift CSVs keep the rare dense clusters.

## Third pass: all ten feature sets, impact and table sizing (`run-1m-3m-allsets/`, 2026-12-01)

Build DCM-2728-687db8d2, `--engram-sets all`, same batches (hashes identical; 3×3 results identical to the earlier runs), 462 s, 13.0 GB peak. Unit tests `EngramFeatureKeyTests`: 23/23 passed.

Impact at 3M positions, sets ordered by bits per lookup (patterns seen ≥ 100×; rows = fewest top-impact patterns holding that share of the set's impact):

| set | bits / lookup | move | outcome | patterns ≥ 100× | rows 50 % | 80 % | 90 % | 95 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pawn window 5×5 | 1.002 | 0.988 | 0.014 | 111,932 | 1,614 | 20,227 | 46,394 | 70,081 |
| pawn files | 0.729 | 0.709 | 0.020 | 19,926 | 1,043 | 6,401 | 11,000 | 14,515 |
| 3×3 patch | 0.616 | 0.605 | 0.011 | 84,815 | 1,286 | 12,007 | 26,206 | 40,548 |
| 3×3 + rank | 0.592 | 0.580 | 0.012 | 100,841 | 1,709 | 16,056 | 33,757 | 50,299 |
| 3×3 + file | 0.584 | 0.573 | 0.011 | 108,104 | 1,819 | 17,698 | 36,719 | 54,127 |
| 3×3 + square | 0.554 | 0.542 | 0.012 | 118,903 | 2,331 | 20,014 | 40,875 | 59,714 |
| rays | 0.543 | 0.535 | 0.009 | 26,743 | 452 | 3,109 | 7,142 | 12,028 |
| knight squares | 0.519 | 0.511 | 0.009 | 55,282 | 830 | 6,765 | 15,876 | 26,021 |
| king zone | 0.410 | 0.396 | 0.014 | 3,333 | 69 | 606 | 1,192 | 1,718 |
| material | 0.069 | — | 0.069 | 2,979 | 184 | 781 | 1,234 | 1,627 |

Caveats before reading the ranking as final: bits per lookup favour sets whose keys read more squares (a larger region involves more moves; the pawn window reads 25), move bits include what the pattern makes legal, and the top-impact patterns are dominated by opening pawn structures (the mover's home pawn rows). Material is one lookup per position, so its 0.069 bits per lookup is per position.

## Fourth pass: fair comparison (`run-1m-3m-fair/`, 2026-12-01)

Build DCM-2731-87082b5e; same batches (hashes identical); 1,292 s, 18.6 GB peak. The legality pass rebuilt every sampled position: the played move was among its legal moves in all 283,322,998 involved lookups. Unit tests `EngramFeatureKeyTests`: 27/27 passed.

At 3M positions; impact / lookup = choice + outcome per lookup (corrected 2026-12-01: the first version of this table and of the report showed the positive-only total, which noise inflates — pawn files 0.119, pawn window 0.117); legality share = the part of the move bits explained by what the pattern makes legal:

| set | impact / lookup | choice / lookup | outcome / lookup | involvement | choice / involved | legality share | rows 50 % | 80 % | 90 % | 95 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pawn files | 0.070 | 0.050 | 0.020 | 33.8 % | 0.149 | 93 % | 420 | 4,848 | 8,762 | 11,547 |
| pawn window 5×5 | 0.047 | 0.033 | 0.014 | 35.7 % | 0.093 | 97 % | 1,208 | 19,955 | 41,947 | 58,713 |
| king zone | 0.088 | 0.074 | 0.014 | 15.1 % | 0.491 | 81 % | 14 | 260 | 789 | 1,378 |
| 3×3 + square | 0.086 | 0.073 | 0.012 | 14.5 % | 0.505 | 86 % | 900 | 14,951 | 35,681 | 56,639 |
| 3×3 + file | 0.082 | 0.070 | 0.011 | 15.6 % | 0.452 | 88 % | 855 | 13,238 | 32,188 | 51,260 |
| 3×3 + rank | 0.077 | 0.065 | 0.012 | 16.0 % | 0.406 | 89 % | 996 | 13,623 | 31,281 | 48,728 |
| 3×3 patch | 0.072 | 0.061 | 0.011 | 17.0 % | 0.360 | 90 % | 789 | 10,882 | 25,200 | 39,747 |
| material | 0.069 | — | 0.069 | — | — | — | 184 | 781 | 1,234 | 1,627 |
| knight squares | 0.045 | 0.036 | 0.009 | 15.7 % | 0.232 | 93 % | 589 | 6,336 | 15,264 | 24,768 |
| rays | 0.034 | 0.025 | 0.009 | 14.7 % | 0.171 | 95 % | 133 | 2,190 | 6,559 | 11,141 |

Added on top of the 3×3 patch (per involved lookup of the 3×3 window): +rank +0.046 choice bits, +file +0.092, +square +0.145; pawn window (joint key) +0.423, knight squares (joint key) +0.453.

- Legality explains 81–97 % of every set's move bits: most of what a pattern "predicts" about the move is which moves it allows.
- Beyond legality, per involved lookup, the king zone and the 3×3 family with position (+square, +file) carry the most (0.45–0.50 bits); the pawn sets carry little per involved lookup but are involved in more lookups.
- Caveats: per-lookup figures still differ in keys per position (pawn files 8, rays 46, king zone 2, the others 64); the joint-key overlap figures cover only joint keys seen ≥ 100 times (18 M of the patch's ~33 M involved lookups) and finer keys overfit more in-sample, so they likely overstate what the pawn window and knight squares add.

## 16M positions (`run-16m/`, 2026-12-01)

Build DCM-2733-bc8d6668 (each pass frees its replay buffer before the next); checkpoints 1M, 3M, 16M; 7,844 s (2 h 11 min), 22.0 GB peak, one process. Its 1M and 3M frequency files are byte-identical to the earlier runs'; the played move was legal in every involved lookup.

| set | choice / involved, 3M → 16M | impact / lookup (16M) | rows 90 %, 3M → 16M | rows 95 %, 3M → 16M | patterns ≥ 100×, 3M → 16M |
|---|---:|---:|---:|---:|---:|
| 3×3 + square | 0.504 → 0.502 | 0.097 | 35,681 → 103,040 | 56,639 → 180,446 | 118,903 → 421,168 |
| king zone | 0.490 → 0.469 | 0.096 | 789 → 2,062 | 1,378 → 4,105 | 3,333 → 11,482 |
| 3×3 + file | 0.451 → 0.455 | 0.091 | 32,188 → 82,885 | 51,260 → 146,639 | 108,104 → 355,836 |
| 3×3 + rank | 0.405 → 0.413 | 0.086 | 31,281 → 79,075 | 48,728 → 136,350 | 100,841 → 322,923 |
| material | — | 0.084 | 1,234 → 3,517 | 1,627 → 4,900 | 2,979 → 9,644 |
| 3×3 patch | 0.359 → 0.369 | 0.079 | 25,200 → 56,389 | 39,747 → 100,023 | 84,815 → 253,750 |
| knight squares | 0.232 → 0.236 | 0.047 | 15,264 → 26,655 | 24,768 → 51,075 | 55,282 → 146,054 |
| rays | 0.171 → 0.164 | 0.034 | 6,559 → 9,045 | 11,141 → 20,348 | 26,743 → 66,655 |
| pawn files | 0.148 → 0.039 | 0.033 | 8,762 → 13,953 | 11,547 → 23,040 | 19,926 → 54,297 |
| pawn window 5×5 | 0.092 → 0.018 | 0.021 | 41,947 → 87,432 | 58,713 → 150,110 | 111,932 → 357,520 |

Added choice bits on top of the 3×3 patch at 16M: +rank +0.044, +file +0.085, +square +0.133; pawn window (joint) +0.405, knight squares (joint) +0.428. **Overstated** — in-sample, and each joint key's bits are over its own eligible lookups (the common positions) against the patch's over all of its lookups; see the held-out section below.

- Choice bits per involved lookup are stable from 3M to 16M for the 3×3 family, king zone, knight squares and rays: those per-pattern estimates have converged. The pawn sets' fell four- to five-fold (pawn files 0.148 → 0.039, pawn window 0.092 → 0.018): their 3M values were mostly in-sample fit, and they carry almost nothing beyond legality.
- The row counts are not converged: rows for 90 % of impact grow 2–3× from 3M to 16M (patterns crossing 100 sightings keep adding impact). They are a lower bound for a table trained on the full corpus; the growth rate between checkpoints is the better guide to sizing.
- Best per key: 3×3 + square and the king zone (~0.5 choice bits per involved lookup; the king zone needs only ~2k rows for 90 %).

## 16M held out and matched (`run-16m-heldout/`, 2026-12-01)

Build DCM-2735-10a81bec; same command as `run-16m/`; 14,036 s (3 h 54 min), 20.4 GB maximum resident. Passes 4–5 (plan, "Fifth pass"): move distributions fitted on the even-indexed sampled positions (8M), scored on the odd-indexed ones (8M, 839,335,556 involved lookups), pseudocount 0.5 per legal move. Checks:
- In-sample outputs: every 1M / 3M / 16M file from passes 1–3 is byte-identical to `run-16m/`'s.
- Batch hashes: all passes equal (`passes_batch_hashes_equal`).
- Played move legal: 0 lookups where it was not.

| set | scored involved lookups | held-out choice / involved | in-sample |
|---|---:|---:|---:|
| 3×3 + square | 85,239,842 | 0.473 | 0.503 |
| king zone | 2,713,469 | 0.450 | 0.470 |
| 3×3 + file | 89,262,451 | 0.429 | 0.455 |
| 3×3 + rank | 90,812,841 | 0.391 | 0.414 |
| 3×3 patch | 94,144,451 | 0.351 | 0.370 |
| knight squares | 84,135,837 | 0.224 | 0.236 |
| rays | 55,900,736 | 0.148 | 0.164 |
| pawn files | 23,503,227 | −0.006 | 0.039 |
| pawn window 5×5 | 198,046,904 | −0.026 | 0.018 |

Matched overlap — the patch scored on exactly the lookups where the other key is eligible and involved, at the same window:

| added to the patch | how | matched lookups | set | patch, same lookups | added | patch, all its lookups |
|---|---|---:|---:|---:|---:|---:|
| 3×3 + rank | contains the patch | 90,812,841 | 0.391 | 0.352 | +0.039 | 0.351 |
| 3×3 + file | contains the patch | 89,262,451 | 0.429 | 0.352 | +0.077 | 0.351 |
| 3×3 + square | contains the patch | 85,239,842 | 0.473 | 0.358 | +0.115 | 0.351 |
| pawn window 5×5 | joint key | 60,484,846 | 0.728 | 0.413 | +0.315 | 0.351 |
| knight squares | joint key | 55,090,952 | 0.750 | 0.437 | +0.313 | 0.351 |

- Overfit was small for keys with many sightings per pattern (0.02–0.03 bits; 3×3 family, king zone, knight squares, rays) and the whole of the pawn sets' signal: alone, both are below a uniform pick among legal moves held out.
- The joint keys' +0.405 / +0.428 were overstated by about a quarter: −0.06 / −0.09 from the easier population (patch 0.413 / 0.437 on those lookups vs 0.351 overall), about −0.03 from in-sample fit. What remains, +0.31 bits per matched lookup, is held out.
- What +0.31 measures: a key that sees the 3×3 patch together with the pawns of the 5×5 around it (or the knight-move squares) predicts the played move better than the 3×3 alone. That is wider context, which the network's convolutions also reach (3 blocks of 3×3 see 7×7 plus the stem). It does not say a table adds anything beyond what the network already computes; only a trained comparison can.
- The joint keys cover 64 % / 59 % of the patch's involved lookups (eligible ≥ 100 sightings); the rest has no row.

## Sixth pass: table width and hashed rows for 3×3 + square (`run-16m-capacity/`, 2026-12-02)

Build DCM-2738-49fa6fc9; the 16M command with `--engram-sets patch3x3_square`; 4,395 s, 9.6 GB maximum resident. Plan: "Sixth pass". Fit half: 101,540,391 involved lookups, 6,502,446 patterns, 14,946,563 (pattern, move code) pairs; width fit over the 419,371 eligible patterns, 554 move codes. Checks:
- Exact score over eligible lookups: identical to `run-16m-heldout/`'s 0.473178 (the run checks it).
- Batch hashes: all passes equal. Played move legal: 0 lookups where it was not.

Width (check 1), held-out choice bits per eligible involved lookup:

| width | parameters | fit loss (bits) | convergence | held out | gap to exact |
|---:|---:|---:|---:|---:|---:|
| 4 | 1,680,254 | 4.399 | 4.7e-3 | −0.032 | 0.505 |
| 8 | 3,359,954 | 3.484 | 5.6e-3 | 0.230 | 0.243 |
| 16 | 6,719,354 | 2.976 | 3.5e-3 | 0.438 | 0.036 |
| 32 | 13,438,154 | 2.881 | 8.4e-4 | 0.472 | 0.0015 |
| 64 | 26,875,754 | 2.869 | 1.8e-4 | 0.473 | −0.00001 |
| exact | | | | 0.473 | |

Hashed rows (check 2), geometric combination, gap to exact (eligible / all involved lookups; exact all = 0.463):

| rows per head | 1 head | 2 heads | 3 heads |
|---|---|---|---|
| 2^17 | 0.066 / 0.182 | 0.038 / 0.126 | 0.029 / 0.108 |
| 2^18 | 0.036 / 0.115 | 0.016 / 0.069 | 0.009 / 0.054 |
| 2^19 | 0.019 / 0.068 | 0.006 / 0.034 | 0.002 / 0.023 |
| 2^20 | 0.010 / 0.038 | 0.002 / 0.016 | −0.0003 / 0.009 |
| 2^21 | 0.005 / 0.020 | 0.0007 / 0.007 | −0.0005 / 0.004 |

Collisions at 2^20 × 3 heads: 89 % of eligible lookups (75 % of all) have a row of their own (≥ 90 % of its lookups); 0.6 % (11 %) are crowded out in every row. Arithmetic combination is 0.001–0.007 worse than geometric throughout.

- **Width 32.** Width 16 loses 0.036 bits (8 % of the signal); 32 is within 0.0015 and 64 equals the exact table. Widths 4–16 were still improving at 400 iterations (relative change 3.5–5.6e-3), so their gaps are upper bounds; 32 and 64 had converged. This is one vector per pattern read through a shared linear map — a network reading the row through more layers may need less.
- **2^20 rows × 3 heads** is the smallest configuration inside both thresholds (≤ 0.005 eligible, ≤ 0.01 all); 2^21 × 2 also passes with more rows (4.2M vs 3.1M). Three heads beat two at every size, and a second head is worth about a doubling of rows.
- Size at width 32: 3 × 2^20 × 32 = 100.7M parameters (384 MB fp32, plus as much again for momentum) — about 60× R-mxrv's 1.7M trunk; per position the network reads 64 squares × 3 rows. At 2^19 × 3: 50.3M parameters, gap 0.002 eligible / 0.023 all.
- The rare patterns are where hashing costs most (the all-lookups gap is several times the eligible one): at 16M they have few fit counts of their own, so sharing a row hurts them more.

### 64M positions (`run-64m-capacity/`, 2026-12-02)

Same build and command at `--engram-positions 64000000`; 17,142 s (4 h 46 min), 12.2 GB maximum resident. Fit half: 406,101,247 involved lookups, 14,407,498 patterns (16M: 6.5M), 36,997,615 (pattern, code) pairs; 1,117,859 eligible patterns (16M: 419,371). Checks: exact eligible score equals the fifth-pass computation (0.483318); batch hashes equal; played move legal everywhere.

| | 16M | 64M |
|---|---:|---:|
| exact, eligible / all | 0.473 / 0.463 | 0.483 / 0.480 |
| width 16 gap | 0.036 | 0.047 |
| width 32 gap | 0.0015 | 0.0030 |
| width 64 gap | 0.0000 | 0.0000 |

Hashed rows, geometric, gap to exact (eligible / all):

| rows per head | 2 heads 16M | 2 heads 64M | 3 heads 16M | 3 heads 64M |
|---|---|---|---|---|
| 2^19 | 0.006 / 0.034 | 0.017 / 0.057 | 0.002 / 0.023 | 0.010 / 0.044 |
| 2^20 | 0.002 / 0.016 | 0.006 / 0.028 | −0.0003 / 0.009 | 0.002 / 0.019 |
| 2^21 | 0.0007 / 0.007 | 0.002 / 0.013 | −0.0005 / 0.004 | −0.0001 / 0.007 |

Collisions, 3 heads, eligible lookups with a clean row: 2^20 82 % (16M: 89 %), 2^21 91 % (16M: 96 %).

- **Width 32 still holds** (gap 0.003, within the 0.01 rule), though the gap doubled with four times the data; width 16's grew from 0.036 to 0.047.
- **Rows needed doubled for four times the data.** At 64M the smallest passing configuration is 2^21 × 3 heads (2^20 × 3 now misses the all-lookups threshold: 0.019); at 16M it was 2^20 × 3. Rows scale roughly with the square root of the data here.
- **Training scale.** R-mxrv has sampled ~600M positions by step 150,000 — about 9× this run. At the same rate that suggests about 3× more rows again (~2^22.5 per head), beyond the 3 × 21 bits one 64-bit mix provides. A trained table need not match a count table exactly, and the eligible-lookup gap at 2^21 × 3 is already 0; the remaining gap is on rare patterns.
- **Size:** 3 × 2^21 × 32 = 201.3M parameters (768 MB fp32, plus momentum) — about 120× R-mxrv's 1.7M trunk; still 64 squares × 3 rows read per position.


## Reproduce

```
B="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/DCM-2738-49fa6fc9.app/Contents/MacOS/DrewsChessMachine"   # earlier runs: DCM-2735-10a81bec, DCM-2733-bc8d6668, DCM-2706-fec5a966, DCM-2716-0e4d1151, DCM-2722-fa3b2129, DCM-2728-687db8d2, DCM-2731-87082b5e
"$B" --engram-frequency 20260704-215145-op24Gp \
  --engram-parameters experiments/20261201-mxrv-5x3x3-elite/parameters.json \
  --engram-model "$HOME/Library/Application Support/DrewsChessMachine/Models/20261201-041023-20261201-3-MxRV-manual.safetensors" \
  --engram-seed 7039237889981393104 --engram-positions 1000000,3000000,16000000 --engram-sets all --engram-out <new folder>
# sixth pass only: --engram-positions 16000000 (or 64000000) --engram-sets patch3x3_square
python3 scripts/engram_frequency_report.py <new folder>
```

`run-1m-3m/manifest.json` records the corpus shards (seal SHA-256), the parameter snapshot, the model SHA-256 and the batch hashes to check a rerun against.

## Seventh pass: separate tables vs the joint key (16M, 2026-12-05)

Build DCM-2858-668db516; the 16M command with `--engram-sets patch3x3,pawn_window5x5,knight_squares`, output `run-16m-separate/`; 15,006 s (4 h 10 min), 18.5 GB maximum resident (25.8 GB peak footprint). Check: every row shared with `run-16m-heldout/` (`held-out.csv` 6 rows, `held-out-overlap.csv` 3 rows) is identical.

Held-out choice bits per involved lookup, on the lookups where the joint key is eligible and involved (`held-out-separate.csv`):

| other set | lookups | patch alone | other set alone (3×3-window moves) | separate: arithmetic | separate: geometric | separate: product | separate: best p1^a·p2^b | joint key |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pawn_window5x5 | 60,484,846 | 0.4131 | 0.3109 | 0.5217 | 0.5496 | 0.2721 | 0.5496 (a 0.5, b 0.5) | 0.7277 |
| knight_squares | 55,090,952 | 0.4368 | 0.1238 | 0.4641 | 0.4876 | 0.2301 | 0.5118 (a 0.75, b 0.25) | 0.7498 |

Share of the joint key's gain over the patch that the best separate combination recovers: pawn window 43 % ((0.5496 − 0.4131) / (0.7277 − 0.4131)), knight squares 24 %. The remaining 57 % / 76 % is interaction that only a key over both carries. Limit: the combinations are fixed statistical mixes of two exact tables; a network summing two learned rows could, through its later layers, recover some of the interaction (not measured here).
