"""T-009 retry: match the baseline's associated calls to our annotated calls by pick overlap.

The baseline associations (Zenodo record 21220346, associations.zip, `Baseline` variant) hold,
per window, every associated call as its set of find_peaks picks (channel index, time index):
`assoc_pair/{north,south}/{hf,lf}/item_k` (two-cable calls; item k on North pairs with item k
on South) and `assoc/{north,south}/{hf,lf}/item_k` (one-cable calls). Batch 1 has 97 + 79 = 176
of them, the rows of batch1_localizations_with_coords.csv.

Indices map to physical units through each file's metadata: dist = (c0 + step*i) * dx with
selected_channels = (c0, c1, step), time = j / fs (equal to the denoised SNR netCDF axes).

Score of an annotated call c against an associated call a on one cable: the fraction of c's
annotation picks that have a pick of a within +/- GL/2 along the cable and +/- TOL_S in time.
An association matches its best call when that score >= MIN_HIT and beats the runner-up by
>= MIN_MARGIN. Two-cable associations are then: same_call (both cables match one annotated
call), cross_pair (each cable matches a different annotated call), one_side, or none.

Usage: python -I paper/scripts/t009_match_baseline_by_picks.py <assoc_root> <out_prefix> [tol_s]
  assoc_root  .../associations  (contains Batch{1-5}/Baseline/*.h5)
"""
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from dclde_localization.physics.picks import load_picks  # noqa: E402

TOL_S = 0.25
HALF_GL_M = 25.6
MIN_HIT = 0.5
MIN_MARGIN = 0.2
CABLES = ("north", "south")


def axes(h5):
    """dist = (c0 + step * i) * dx, time = j / fs from the file's metadata. On 2021-11-04 02:00:02
    this equals the denoised SNR netCDF axes to 0.01 m (checked), and needs no netCDF on disk."""
    out = {}
    for cab in CABLES:
        a = h5[f"metadata/{cab}"].attrs
        c0, _, step = (int(v) for v in a["selected_channels"])
        nch, ns = (int(v) for v in a["data_shape"])
        out[cab] = ((c0 + step * np.arange(nch)) * float(a["dx"]), np.arange(ns) / float(a["fs"]))
    return out


def to_phys(arr, ax):
    dist, t = ax
    d, tt = dist[arr[0]], t[arr[1]]
    o = np.argsort(d, kind="stable")
    return d[o], tt[o]


def hit_stats(ad, at, sd, st):
    """Fraction of annotation picks (ad, at) with an association pick (sd, st; sorted by sd) nearby."""
    lo = np.searchsorted(sd, ad - HALF_GL_M)
    hi = np.searchsorted(sd, ad + HALF_GL_M, side="right")
    dts = np.full(len(ad), np.inf)
    signed = np.full(len(ad), np.nan)
    for k in range(len(ad)):
        if hi[k] > lo[k]:
            dt = st[lo[k]:hi[k]] - at[k]
            j = int(np.argmin(np.abs(dt)))
            dts[k], signed[k] = abs(dt[j]), dt[j]
    hit = dts <= TOL_S
    return float(hit.mean()), (float(np.median(signed[hit])) if hit.any() else np.nan)


def load_assocs(h5, ax):
    """List of dicts: id, kind, band, picks per cable (physical), pair_loc per cable."""
    out = []
    for band in ("hf", "lf"):
        g = h5.get(f"assoc_pair/north/{band}")
        n = len(g) if g is not None else 0
        for k in range(n):
            item = f"item_{k}"
            rec = {"id": f"pair/{band}/{k}", "kind": "pair", "band": band, "picks": {}}
            for cab in CABLES:
                rec["picks"][cab] = to_phys(h5[f"assoc_pair/{cab}/{band}/{item}"][:], ax[cab])
                pl = h5.get(f"pair_loc/{cab}/{band}/{item}")
                if pl is not None:
                    rec[f"loc_{cab}"] = pl[:]
            out.append(rec)
        for cab in CABLES:
            g = h5.get(f"assoc/{cab}/{band}")
            n = len(g) if g is not None else 0
            for k in range(n):
                rec = {"id": f"single/{cab}/{band}/{k}", "kind": f"single_{cab}", "band": band,
                       "picks": {cab: to_phys(h5[f"assoc/{cab}/{band}/item_{k}"][:], ax[cab])}}
                out.append(rec)
    return out


def main(assoc_root: Path, out_prefix: str):
    picks = load_picks(REPO / "fixtures/das_calls.csv.gz")
    picks["cab"] = picks.cable.str.lower()
    rows, call_rows = [], []
    for h5f in sorted(assoc_root.glob("Batch*/Baseline/association_*.h5")):
        batch = int(re.search(r"Batch(\d)", str(h5f)).group(1))
        stamp = re.search(r"association_(.+)\.h5", h5f.name).group(1)       # 2021-11-04_02-00-02
        window = stamp.replace("-", "_").replace("_", "-", 2)                # 2021-11-04_02_00_02
        p = picks[picks.window == window]
        calls = {cab: {c: (s.dist.to_numpy(float), s.time.to_numpy(float), s.call_type.mode().iloc[0])
                       for c, s in p[p.cab == cab].groupby("call")} for cab in CABLES}
        with h5py.File(h5f, "r") as h5:
            ax = axes(h5)
            assocs = load_assocs(h5, ax)
        claims = {}                                    # (cable, call) -> association ids
        for a in assocs:
            row = {"batch": batch, "window": window, "assoc": a["id"], "kind": a["kind"],
                   "band": a["band"].upper()}
            got = {}
            for cab, (sd, st) in a["picks"].items():
                row[f"{cab}_n_assoc_picks"] = len(sd)
                row[f"{cab}_span_km"] = f"{sd.min() / 1e3:.1f}-{sd.max() / 1e3:.1f}"
                row[f"{cab}_t_med_s"] = float(np.median(st))
                scores = sorted(((hit_stats(ad, at, sd, st), c) for c, (ad, at, _) in calls[cab].items()),
                                key=lambda x: -x[0][0])
                (s1, dt1), c1 = scores[0] if scores else ((0.0, np.nan), None)
                s2 = scores[1][0][0] if len(scores) > 1 else 0.0
                ok = c1 is not None and s1 >= MIN_HIT and s1 - s2 >= MIN_MARGIN
                row.update({f"{cab}_best_call": c1, f"{cab}_best_hit": s1, f"{cab}_second_hit": s2,
                            f"{cab}_dt_med_ms": dt1 * 1e3, f"{cab}_ok": ok})
                if ok:
                    got[cab] = c1
                    row[f"{cab}_call"] = c1
                    row[f"{cab}_call_cables"] = "+".join(sorted(p[p.call == c1].cab.unique()))
                    claims.setdefault((cab, c1), []).append(a["id"])
            if a["kind"] == "pair":
                if len(got) == 2:
                    row["status"] = "same_call" if got["north"] == got["south"] else "cross_pair"
                else:
                    row["status"] = "one_side" if got else "none"
            else:
                row["status"] = "matched" if got else "none"
            for cab in CABLES:
                if f"loc_{cab}" in a:
                    x, y, z, t0 = a[f"loc_{cab}"]
                    row.update({f"loc_{cab}_x": x, f"loc_{cab}_y": y, f"loc_{cab}_z": z, f"loc_{cab}_t0": t0})
            rows.append(row)
        for c in p.call.unique():
            cabs = sorted(p[p.call == c].cab.unique())
            rec = {"batch": batch, "window": window, "call": c, "cables": "+".join(cabs),
                   "call_type": p[p.call == c].call_type.mode().iloc[0]}
            for cab in cabs:
                ids = claims.get((cab, c), [])
                rec[f"{cab}_n_assoc"] = len(ids)
                rec[f"{cab}_assocs"] = ";".join(ids)
            call_rows.append(rec)
        print(f"{window}: {len(assocs)} associations, {p.call.nunique()} annotated calls", flush=True)

    df, dc = pd.DataFrame(rows), pd.DataFrame(call_rows)
    df.to_csv(f"{out_prefix}_assocs.csv", index=False)
    dc.to_csv(f"{out_prefix}_calls.csv", index=False)
    summarize(df, dc)


def summarize(df, dc):
    for b, g in list(df.groupby("batch")) + [("all", df)]:
        gc = dc if b == "all" else dc[dc.batch == b]
        print(f"\nBatch {b}: {len(g)} associations "
              f"({(g.kind == 'pair').sum()} two-cable, {(g.kind != 'pair').sum()} one-cable)")
        print("  " + g.groupby(["kind", "status"]).size().to_string().replace("\n", "\n  "))
        cp = g[g.status == "cross_pair"]
        if len(cp):
            kinds = (cp.north_call_cables + " / " + cp.south_call_cables).value_counts().to_dict()
            print(f"  cross_pair, annotated cables of the North / South call: {kinds}")
        for cab in CABLES:
            n = f"{cab}_n_assoc"
            have = gc[n].notna()
            print(f"  {cab}: annotated calls on this cable {have.sum()}, claimed by an association "
                  f"{(gc.loc[have, n] > 0).sum()}, by > 1 {(gc.loc[have, n] > 1).sum()}; "
                  f"associations matched {g[f'{cab}_ok'].fillna(False).astype(bool).sum()}"
                  f"/{g[f'{cab}_n_assoc_picks'].notna().sum()}; median hit {g.loc[g[f'{cab}_ok'] == True, f'{cab}_best_hit'].median():.2f}, "
                  f"assoc - annotation {g.loc[g[f'{cab}_ok'] == True, f'{cab}_dt_med_ms'].median():+.0f} ms")
        two = gc[gc.cables == "north+south"]
        both = ((two.north_n_assoc > 0) & (two.south_n_assoc > 0)).sum()
        print(f"  two-cable annotated calls: {len(two)}; claimed on both cables {both}; "
              f"as one baseline two-cable call {(g.status == 'same_call').sum()}")


if __name__ == "__main__":
    if len(sys.argv) > 3:
        TOL_S = float(sys.argv[3])
    main(Path(sys.argv[1]), sys.argv[2])
