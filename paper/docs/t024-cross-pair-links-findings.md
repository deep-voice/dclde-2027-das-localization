# T-024 — Linking the cross-pair calls into the two-cable set

*2026-12-01 · amit · status: result; 20 linked calls on the 35 window pairs on disk*

T-009 found baseline two-cable associations whose North picks match one annotated call and
whose South picks match a different one ("cross pairs"). They solve as one source as well as
annotated two-cable calls do (σ 92 vs 103 ms; shuffled pairings 1409 ms). This links them and
reruns T-017 and T-023 with the larger set.

## Links

`paper/scripts/t024_build_links.py` → `paper/results/t024_links.csv`. From the 54 solvable cross
pairs (all 5 batches), each filter keeps:

| Filter | Kept |
|---|---|
| Both calls one-cable (North-only + South-only) | 49 |
| Joint σ < 250 ms | 48 |
| Basin separation ≤ 500 m | 32 |
| Same call type, each call in one link only | 32 |

- 32 links: 7 / 2 / 14 / 7 / 2 in batches 1–5.
- **The ambiguity filter does most of the cutting.** 31% of cross pairs are basin-ambiguous,
  against 2% of annotated two-cable calls. These are the weakly picked calls, which is likely why
  the annotators didn't link them.
- `apply_links(picks, links)` relabels each South call to its North partner's ID.
  `t017_position_correction.py` and `t023_findpeaks_vs_dense.py` take `--links <csv>`; without it
  they behave as before. The fixture is unchanged.
- **20 of the 32 links fall in the 35 window pairs on disk**, so T-017 and T-023 gain 20 calls
  each.

## T-017 with links (`paper/results/t024_t017_all*`)

Medians:

| | Before (T-017) | With links |
|---|---|---|
| Two-cable calls kept | 117 | 137 |
| Held-out calls scored | 115 | 130 |
| Own cluster, North smooth σ | 83.6 → 38.9 ms (lower in 106/115) | 83.9 → 43.2 ms (lower in 117/130) |
| Own cluster, South smooth σ | 84.9 → 38.8 ms (lower in 109/115) | 84.0 → 41.1 ms (lower in 122/130) |
| Re-solve σ | 113.4 → 70.5 ms | 113.7 → 73.9 ms |
| Control (cluster ≥ 3 km), re-solve σ | 112.6 → 126.7 ms | 113.5 → 124.1 ms |
| Leave-window-out, North / South smooth | 83.7 → 38.0 / 82.8 → 38.2 ms (n = 107) | 84.5 → 40.5 / 80.6 → 39.3 ms (n = 121) |

The linked calls on their own (normal run, n = 15 of the 130 held-out calls):

| | Linked calls | Original calls in the same run |
|---|---|---|
| North smooth σ | 87.2 → 48.2 ms | 83.7 → 40.2 ms |
| South smooth σ | 74.6 → 39.0 ms | 84.9 → 41.1 ms |
| Re-solve σ | 118.0 → 78.1 ms | 113.4 → 73.4 ms |

## T-023 with links (`paper/results/t024_t023_all*`)

| | Before (n = 118) | With links (n = 136–137) | Linked only (n = 20) |
|---|---|---|---|
| Two-cable σ, common stations, dense / find_peaks | 106.6 / 130.2 ms | 106.6 / 127.5 ms | 102.6 / 107.9 ms |
| N–S offset, dense / find_peaks | +22.2 / +37.7 ms | +27.3 / +37.9 ms | **+49.7 / +65.0 ms** |
| Dense σ lower | 106/118 | 122/136 | – |
| Position difference between pickers | 78 m | 74 m | 65 m |

## What this shows

- **The T-017 result holds on the larger set.** The own-cluster correction still about halves the
  km-scale term on both cables, in 90–94% of calls. The control (a cluster ≥ 3 km away) still
  makes things worse.
  - The after-correction medians rise by 2–4 ms, mostly from the North side of the linked calls
    (48 ms after, against 40 ms for the others).
  - The correction is learned from fewer, noisier neighbours for the linked calls. Their clusters
    gained members, but each linked call is new to its cluster.
- **The dense picker's advantage over find_peaks holds:** dense σ is lower in 122 of 136 calls.
  On the linked calls alone the gap is small (102.6 vs 107.9 ms).
- **The linked calls have a larger North–South offset: about +50 ms, against +22 ms.** This bears
  on T-019. Either these calls really are offset (a different source region or path), or some of
  the links pair calls whose picks don't share an onset convention across cables. The N–S offset
  is now the most useful thing to look at in T-019, and the linked calls are the cases to start
  from.
- **Practical outcome.** T-010's two-cable reference set can grow from 166 to about 198 calls (32
  links), but the linked calls are a lower-quality tier:
  - T-025 found them a median 340 m from the baseline, against 83 m for annotated two-cable calls;
  - their N–S offset is larger.

  Recommendation: keep them as a separate tier (flag `linked = True`), report T-010 with and
  without them, and don't pool them silently.

## Limits

- Only 20 linked calls are on disk; the other 12 need the remaining window pairs (T-022).
- "Same source" rests on the joint solve fitting well. Nothing independent confirms the annotators
  meant the same call.
