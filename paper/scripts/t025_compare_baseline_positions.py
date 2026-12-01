"""T-025: our positions against the published baseline on the calls T-009 matched.

Inputs:
- <t009_prefix>_pair_check.csv: our two-cable solves (annotation picks, ConstantC 1480,
  z = -30 m) of every Batch 1-5 baseline two-cable association whose cables matched annotated
  calls (same_call and cross_pair), with source time t0_s relative to the window start.
- batch1_localizations_with_coords.csv: the published baseline (Goestchel et al.), 97 pair rows,
  local x/y in the same frame as our solver, z = -30 m, `utc` = source time.

Join: the association files' pair_loc entries are a different run (z = -40 m) and do not follow
the CSV's row order, so the join is by time. Candidates are the CSV pair rows of the same band
whose utc lies within [t - DT_LO, t + DT_HI] of our source time t. Calls and rows are then paired
one-to-one (linear assignment on |dt + 0.5 s|, the centre of the flooring interval). Position
plays no part in the join, so the position difference is a fair measure.

Usage: python -I paper/scripts/t025_compare_baseline_positions.py <t009_prefix> <baseline_csv> <out_prefix>
"""
import sys

import numpy as np
import pandas as pd

DT_LO, DT_HI = 1.3, 0.3   # utc is the source time floored to the second, so baseline - ours is in (-1, 0]


def window_start(w):
    return pd.Timestamp(w[:10] + " " + w[11:].replace("_", ":"))


def main(prefix, baseline_csv, out_prefix):
    ours = pd.read_csv(f"{prefix}_pair_check.csv")
    ours = ours[(ours.status != "shuffled") & (ours.batch == 1)].copy()
    assoc = pd.read_csv(f"{prefix}_assocs.csv")[["window", "assoc", "band"]]
    ours = ours.merge(assoc, on=["window", "assoc"], how="left")
    ours["t_utc"] = [window_start(w) + pd.Timedelta(seconds=float(t)) for w, t in zip(ours.window, ours.t0_s)]
    base = pd.read_csv(baseline_csv)
    base = base[base.call_type == "pair"].copy()
    base["utc"] = pd.to_datetime(base.utc)
    from scipy.optimize import linear_sum_assignment
    ours = ours.reset_index(drop=True)
    base = base.reset_index().rename(columns={"index": "base_row"})
    dt = np.array([[(b - t).total_seconds() for b in base.utc] for t in ours.t_utc])
    ok = (dt >= -DT_LO) & (dt <= DT_HI) & (ours.band.str.lower().to_numpy()[:, None] == base.sensor.to_numpy()[None, :])
    cost = np.where(ok, np.abs(dt + 0.5), 1e6)
    ai, bi = linear_sum_assignment(cost)
    pick = {a: b for a, b in zip(ai, bi) if ok[a, b]}
    rows = []
    for i, r in ours.iterrows():
        row = {"window": r.window, "assoc": r.assoc, "status": r.status, "band": r.band,
               "north_call": r.north_call, "south_call": r.south_call, "our_x": r.x, "our_y": r.y,
               "our_sigma_ms": r.sigma_ms, "our_sep_m": r.sep_m, "n_cand": int(ok[i].sum())}
        if i in pick:
            b = base.loc[pick[i]]
            row.update({"base_row": int(b.base_row), "base_x": b.x_local, "base_y": b.y_local, "base_wrms_s": b.wrms,
                        "base_deltax_m": b.deltax, "dt_s": dt[i, pick[i]],
                        "pos_diff_m": float(np.hypot(r.x - b.x_local, r.y - b.y_local))})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(f"{out_prefix}_calls.csv", index=False)
    m = df[df.base_row.notna()]
    lines = [f"Batch 1 two-cable calls solved by us: {len(df)} ({(df.status == 'same_call').sum()} same_call, "
             f"{(df.status == 'cross_pair').sum()} cross_pair)",
             f"joined one-to-one to a baseline row by time (-{DT_LO} to +{DT_HI} s, same band): {len(m)}; "
             f"more than one candidate: {(df.n_cand > 1).sum()}; baseline rows used twice: {m.base_row.duplicated().sum()}",
             f"time offset baseline - ours: median {m.dt_s.median():+.2f} s, range {m.dt_s.min():+.2f} to {m.dt_s.max():+.2f} s"]
    for name, g in [("all", m)] + list(m.groupby("status")):
        q = g.pos_diff_m.quantile([0.5, 0.75, 0.9]).round(0).tolist()
        lines.append(f"position difference ours vs baseline, {name} (n={len(g)}): median {q[0]:.0f} m, "
                     f"p75 {q[1]:.0f} m, p90 {q[2]:.0f} m; within 100 m {(g.pos_diff_m < 100).mean():.0%}, "
                     f"within 500 m {(g.pos_diff_m < 500).mean():.0%}")
    big = m[m.pos_diff_m > 500]
    if len(big):
        lines.append(f"> 500 m apart: {len(big)}; their baseline wrms median {big.base_wrms_s.median() * 1e3:.0f} ms "
                     f"(others {m[m.pos_diff_m <= 500].base_wrms_s.median() * 1e3:.0f} ms), our sigma median "
                     f"{big.our_sigma_ms.median():.0f} ms (others {m[m.pos_diff_m <= 500].our_sigma_ms.median():.0f} ms)")
    lines.append(f"baseline deltax (its stated uncertainty) median {m.base_deltax_m.median():.0f} m; "
                 f"diff/deltax median {(m.pos_diff_m / m.base_deltax_m).median():.1f}")
    txt = "\n".join(lines)
    print(txt)
    open(f"{out_prefix}_summary.txt", "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
