"""T-009 check: are the baseline's cross pairs physically one call, and do our positions agree?

Input: <prefix>_assocs.csv from t009_match_baseline_by_picks.py.
For every two-cable association whose cables both matched an annotated call (same_call and
cross_pair), solve the two-cable problem from the annotation picks of the North call and of
the South call (ConstantC 1480, z = -30 m, as in T-005/T-017). As a null, pair each cross_pair
North call with every other South one-cable annotated call in the same window that no
association links to it ("shuffled"). A physically consistent pair has a small residual sigma.

Positions: our (x, y) against the baseline's pair_loc (north and south entries).

Usage: python -I paper/scripts/t009_check_pairs.py <prefix>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t005_step2d_two_cable import rsig, sep, solve_set  # noqa: E402

from dclde_localization.physics.geometry import load_cables
from dclde_localization.physics.picks import load_picks

REPO = Path(__file__).resolve().parents[2]


def solve_calls(cables, picks, nc, sc):
    n, s = picks[(picks.call == nc) & (picks.cable == "North")], picks[(picks.call == sc) & (picks.cable == "South")]
    if len(n) < 5 or len(s) < 5:
        return None
    sol, res = solve_set([(cables["North"], n.dist.to_numpy(float), n.time.to_numpy(float)),
                          (cables["South"], s.dist.to_numpy(float), s.time.to_numpy(float))])
    if sol is None:
        return None
    r = np.concatenate(res)
    return {"x": sol.best.x, "y": sol.best.y, "t0_s": sol.best.t0, "sigma_ms": rsig(r) * 1e3, "sep_m": sep(sol),
            "ns_offset_ms": float(np.median(res[0]) - np.median(res[1])) * 1e3}


def main(prefix):
    cables = load_cables(REPO / "fixtures")
    picks = load_picks(REPO / "fixtures/das_calls.csv.gz")
    df = pd.read_csv(f"{prefix}_assocs.csv")
    pairs = df[df.status.isin(["same_call", "cross_pair"])].copy()
    rows = []
    for _, a in pairs.iterrows():
        r = solve_calls(cables, picks, a.north_call, a.south_call)
        if r is None:
            continue
        row = {"batch": a.batch, "window": a.window, "assoc": a.assoc, "status": a.status,
               "north_call": a.north_call, "south_call": a.south_call, **r}
        for cab in ("north", "south"):
            if pd.notna(a.get(f"loc_{cab}_x")):
                row[f"d_loc_{cab}_m"] = float(np.hypot(r["x"] - a[f"loc_{cab}_x"], r["y"] - a[f"loc_{cab}_y"]))
                row[f"loc_{cab}_z"] = a[f"loc_{cab}_z"]
        rows.append(row)
    # shuffled null: cross_pair North call with other unlinked South-only calls in the window
    linked_south = set(pairs.south_call)
    for _, a in pairs[pairs.status == "cross_pair"].iterrows():
        w = picks[picks.window == a.window]
        south_only = [c for c, g in w.groupby("call") if set(g.cable) == {"South"} and c not in linked_south]
        for sc in south_only:
            r = solve_calls(cables, picks, a.north_call, sc)
            if r:
                rows.append({"batch": a.batch, "window": a.window, "assoc": a.assoc, "status": "shuffled",
                             "north_call": a.north_call, "south_call": sc, **r})
    out = pd.DataFrame(rows)
    out.to_csv(f"{prefix}_pair_check.csv", index=False)
    print(out.groupby("status").agg(n=("sigma_ms", "size"), sigma_med_ms=("sigma_ms", "median"),
                                    sigma_p90_ms=("sigma_ms", lambda x: x.quantile(0.9)),
                                    frac_sigma_lt_250=("sigma_ms", lambda x: (x < 250).mean()),
                                    sep_med_m=("sep_m", "median")).round(2).to_string())
    m = out[out.status != "shuffled"]
    for cab in ("north", "south"):
        c = f"d_loc_{cab}_m"
        if c in m:
            print(f"our position vs baseline pair_loc/{cab}: median {m[c].median():.0f} m, "
                  f"p90 {m[c].quantile(0.9):.0f} m (n={m[c].notna().sum()}); z values {sorted(m[f'loc_{cab}_z'].dropna().unique())[:6]}")
    if {"d_loc_north_m", "d_loc_south_m"} <= set(m):
        best = m[["d_loc_north_m", "d_loc_south_m"]].min(axis=1)
        print(f"nearer of the two: median {best.median():.0f} m; north nearer in "
              f"{(m.d_loc_north_m < m.d_loc_south_m).sum()}/{len(m)}")


if __name__ == "__main__":
    main(sys.argv[1])
