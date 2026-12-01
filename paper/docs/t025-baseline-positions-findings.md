# T-025 — Our positions against the published baseline

*2026-12-01 · amit · status: result on Batch 1 (37 two-cable calls)*

T-009 matched the baseline's associations to our annotated calls by pick overlap. This compares
positions on those calls. Our positions come from the annotation picks, ConstantC(1480) and
z = −30 m. The baseline's come from `batch1_localizations_with_coords.csv`
(Goestchel_JASA_2025b, 33 KB, saved in the gitignored `data/_samples/reference/`; 97 pair rows,
z = −30 m).

## Join

- **Not by the association files.** Their `pair_loc` entries are a different run: z = −40 m, and
  they follow neither the CSV's row order nor its positions. Matching rows in order puts them a
  median 2 km apart; even the nearest entry over the whole batch is a median 115 m away.
- **By source time.** The CSV's `utc` is the baseline's source time, floored to the second. Our
  solve gives a source time too.
  - Candidates for each of our calls: CSV pair rows of the same band with
    utc − ours ∈ [−1.3, +0.3] s.
  - Assignment: one-to-one, by linear assignment on |dt + 0.5 s|.
  - Position takes no part in the join.
- **Result.** 37 of our 40 Batch 1 two-cable solves join; no CSV row is used twice. The offset
  baseline − ours is a median −0.45 s (range −1.19 to +0.19 s), as flooring predicts.
- **Control.** With our times shifted by +20 s, −20 s or −40 s, only 4, 2 and 6 calls join, at
  median distances of 1.6 km, 0.3 km and 22 km. So the time join picks out the call, not just a
  nearby repeat call of the same whale.

Script `paper/scripts/t025_compare_baseline_positions.py`; output
`paper/results/t025_baseline_positions_{calls.csv,summary.txt}`.

## Results

| | n | Median | 75th pct | 90th pct | Within 100 m | Within 500 m |
|---|---|---|---|---|---|---|
| All joined calls | 37 | 93 m | 145 m | 451 m | 54% | 89% |
| `same_call` (annotations link both cables) | 28 | **83 m** | 115 m | 150 m | 64% | 96% |
| `cross_pair` (T-024 calls) | 9 | 340 m | 615 m | 2323 m | 22% | 67% |

- The 4 calls more than 500 m apart have a higher baseline residual (wrms median 172 ms, against
  123 ms for the rest) and a slightly higher one with us (126 vs 111 ms).
- **The baseline's stated uncertainty is too small.** Its `deltax` is a median 8 m, while our
  independent solve of the same call differs by a median 7.3 times that.

## What this shows

- **Same model, different picks: about 80–90 m apart.** On calls both sides pick cleanly, two
  independent pick sets (find_peaks on the denoised SNR, and the annotators') under the same
  sound-speed model and depth give positions a median 83 m apart. That's the same size as the
  dense-vs-find_peaks difference in T-023 (78 m). So **picking alone sets a floor of roughly
  80 m** on agreement between methods, before any model error.
- **`deltax` is not a usable uncertainty for scoring.** Coverage of a stated 1σ would be near
  zero on this evidence. That matters for T-013 (calibration) and for any metric that scores the
  stated uncertainty (T-011).
- **Cross pairs agree less.** On calls the annotators didn't link, positions differ by a median
  340 m. These are the weakly picked calls: T-024 finds 31% of them basin-ambiguous, against 2% of
  linked calls. Treat them as lower quality when adding them to T-017 and T-010.

## Limits

- Batch 1 only: the CSV covers Batch 1, and 3 of our 40 solves have no time match.
- Neither side is ground truth, so this measures agreement, not error.
- One-cable baseline rows (79) aren't compared.
