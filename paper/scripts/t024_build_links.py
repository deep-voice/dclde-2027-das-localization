"""T-024: build the cross-cable link table from the T-009 cross pairs.

A cross pair is a baseline two-cable association whose North picks match one annotated call and
whose South picks match a different one. T-009 showed these solve as one source (sigma 92 ms vs
103 ms for annotated two-cable calls; shuffled pairings 1409 ms).

A link is kept when:
- both annotated calls are one-cable (North-only and South-only), so linking cannot give a call
  two South (or two North) pick sets;
- each call appears in exactly one kept link;
- the joint solve has residual sigma < MAX_SIGMA_MS and an unambiguous basin;
- both calls have the same annotated call type (HF/LF).

Output columns: window, batch, north_call, south_call, linked_call (= north_call), call_type,
sigma_ms, x, y. `apply_links(picks, links)` relabels the South call's picks to the North call's id.

Usage: python -I paper/scripts/t024_build_links.py <t009_prefix> <out_csv>
"""
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
MAX_SIGMA_MS = 250.0
MAX_SEP_M = 500.0


def apply_links(picks: pd.DataFrame, links_csv) -> pd.DataFrame:
    """Relabel each linked South-only call to its North partner's call id."""
    links = pd.read_csv(links_csv)
    m = dict(zip(links.south_call, links.linked_call))
    out = picks.copy()
    south = out.cable == "South"
    out.loc[south, "call"] = out.loc[south, "call"].map(lambda c: m.get(c, c))
    return out


def main(prefix: str, out_csv: str):
    sys.path.insert(0, str(REPO / "src"))
    from dclde_localization.physics.picks import load_picks

    picks = load_picks(REPO / "fixtures/das_calls.csv.gz")
    cab = picks.groupby("call").cable.agg(lambda s: "+".join(sorted(set(s))))
    ctype = picks.groupby("call").call_type.agg(lambda s: s.mode().iloc[0])
    c = pd.read_csv(f"{prefix}_pair_check.csv")
    c = c[c.status == "cross_pair"].copy()
    n0 = len(c)
    c["n_cab"], c["s_cab"] = c.north_call.map(cab), c.south_call.map(cab)
    c["n_type"], c["s_type"] = c.north_call.map(ctype), c.south_call.map(ctype)
    steps = [("both one-cable", (c.n_cab == "North") & (c.s_cab == "South")),
             (f"sigma < {MAX_SIGMA_MS:.0f} ms", c.sigma_ms < MAX_SIGMA_MS),
             (f"basin separation <= {MAX_SEP_M:.0f} m", c.sep_m <= MAX_SEP_M),
             ("same call type", c.n_type == c.s_type)]
    keep = pd.Series(True, index=c.index)
    print(f"cross pairs solved: {n0}")
    for name, m in steps:
        keep &= m
        print(f"  after {name}: {keep.sum()}")
    k = c[keep]
    dup = k.north_call.duplicated(keep=False) | k.south_call.duplicated(keep=False)
    k = k[~dup]
    print(f"  after dropping calls in more than one link: {len(k)}")
    out = pd.DataFrame({"window": k.window, "batch": k.batch, "north_call": k.north_call,
                        "south_call": k.south_call, "linked_call": k.north_call, "call_type": k.n_type,
                        "sigma_ms": k.sigma_ms.round(1), "x": k.x.round(1), "y": k.y.round(1)})
    out.to_csv(out_csv, index=False)
    print(out.groupby("batch").size().to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
