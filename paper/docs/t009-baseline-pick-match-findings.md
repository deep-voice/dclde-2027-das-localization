# T-009 — Matching the baseline's calls to our annotations by pick overlap

*2026-11-22 · amit · status: matched on all 5 batches; positions comparison still open*

Matching the 176 baseline localizations to annotated calls by UTC time failed (0 of 176). The
Zenodo association files (record 21220346, `associations.zip`, `Baseline` variant) store each
associated call as its full set of find_peaks picks. That allows a match by picks instead of by time.

## Data

- `Batch{1-5}/Baseline/association_<window>.h5`, 12 windows per batch.
  - `assoc_pair/{north,south}/{hf,lf}/item_k`: two-cable calls. Item k on North pairs with item k
    on South.
  - `assoc/{north,south}/{hf,lf}/item_k`: one-cable calls.
  - Each is a (2, N) array of (channel index, time index). Physical units come from the file's
    metadata: dist = (c0 + 2·i)·dx and time = j/200. This equals the denoised SNR netCDF axes to
    within 0.01 m.
- Batch 1 has 97 + 79 = 176 associations, the rows of `batch1_localizations_with_coords.csv`.
  All 5 batches together have 1088 (363 two-cable, 725 one-cable).

## Method

Script `paper/scripts/t009_match_baseline_by_picks.py`. Outputs:
`paper/results/t009_pick_match_{assocs,calls}.csv` and `t009_pick_match_summary.txt`.

1. **Per-cable score.** For an annotated call and an association on the same cable, the score is
   the fraction of annotation picks that have an association pick within ±25.6 m (half a gauge
   length) and ±0.25 s.
2. **Per-cable match.** An association matches its best-scoring call when the score is ≥ 0.5 and
   beats the runner-up by ≥ 0.2.
3. **Two-cable categories.** Each two-cable association is then one of:
   - `same_call`: both cables match the same annotated call;
   - `cross_pair`: each cable matches a different annotated call;
   - `one_side`: only one cable matches;
   - `none`.
4. **Physical check** (`t009_check_pairs.py`, output `t009_pick_match_pair_check.csv`).
   - Solve each `same_call` and `cross_pair` from the annotation picks: ConstantC(1480),
     z = −30 m, as in T-005/T-017.
   - Null ("shuffled"): pair each cross-pair North call with the other unlinked South-only
     annotated calls in its window.

## Results

**Per cable, the match is clean.**

| | North | South |
|---|---|---|
| Annotated calls on the cable (all batches) | 322 | 472 |
| … claimed by a baseline association | 270 (84%) | 336 (71%) |
| … claimed by more than one association | 0 | 0 |
| Median hit fraction of matched associations | 0.93 | 0.92 |
| Median time offset, association − annotation | +2 ms | +1 ms |

The results barely depend on the time tolerance. `same_call` counts are 112, 113 and 113 at
0.1 s, 0.25 s and 0.5 s.

**Two-cable associations, all batches (Batch 1 in brackets):**

| Category | All batches | Batch 1 |
|---|---|---|
| `same_call` | 113 | 29 |
| `cross_pair` | 57 | 15 |
| `one_side` | 116 | 43 |
| `none` | 77 | 10 |

- Of the 166 annotated two-cable calls (40 in Batch 1), 130 (34) are claimed on both cables. 113
  (29) of those come out as a single baseline two-cable call.
- Most one-cable associations match no annotated call: 575 of 725. The baseline associates many
  more calls than were annotated.

**Cross pairs are real two-cable calls the annotations don't link.**
- In 51 of 57 cross pairs, a North-only annotated call is paired with a South-only one.
- Solving them as one call works as well as for `same_call`; shuffled pairings do not:

| | n | Residual σ, median | 90th percentile | σ < 250 ms |
|---|---|---|---|---|
| `same_call` | 111 | 103 ms | 143 ms | 99% |
| `cross_pair` | 54 | 92 ms | 175 ms | 98% |
| shuffled null | 240 | 1409 ms | 7951 ms | 7% |

So the annotation set has about 50 calls recorded on both cables under two different call IDs.
Linking them would raise our two-cable calls from 166 to about 216.

**Baseline positions: not resolved.**
- `pair_loc` has one (x, y, z, t0) per cable for each two-cable item, always with z = −40 m. The
  published CSV uses −30 m.
- The North and South entries differ by up to km.
- Against our annotation-pick solves:
  - median distance to `pair_loc/north` 6.3 km;
  - to `pair_loc/south` 856 m;
  - to the nearest `pair_loc` entry in the window 310 m (some within 3 m, so the coordinate frame
    is the same).
- So `pair_loc` isn't simply "the baseline's position for this pair", and the right comparison is
  against the published CSV (lat/lon). That file isn't on disk; `paper/scripts/fetch_reference_data.py`
  restores it.

## What this gives us

- A call-level key between the baseline's 1088 associated calls and our annotations. For Batch 1,
  29 two-cable baseline localizations correspond to one annotated call, plus 15 cross pairs.
- About 50 extra two-cable calls hidden in the annotations, physically confirmed by the solve.
  T-005, T-017 and T-023 used only the 119 two-cable calls on the 35 windows on disk.
- A direct position comparison with the baseline is still pending. It needs the published CSV,
  matched to these associations in the CSV's row order (97 pair rows, then 79 one-cable rows, if
  that order holds), or the meaning of `pair_loc` from the DAS4Whales code.

## Limits

- The annotation picks were used as given. A call the annotators split into two IDs on one cable
  would look like a one-sided match.
- "Physically consistent" means a residual under the null model. It does not prove the
  annotations meant the same call.
