"""This file is fully AI generated, using DeepSeek V4.1 Flash 1017"""
import argparse
import json
import os

CELLS = {
    "SC_pretrained": "ft_sc",
    "SC_scratch": "ft_sc_scratch",
    "MC_partial": "ft_mc",
    "MC_scratch": "ft_mc_scratch",
}

REQUIRED = ("nrmse_first_20", "data", "args", "seed")


def load_results(results_dir):
    cells = {}
    for cell, stem in CELLS.items():
        path = os.path.join(results_dir, stem + ".json")
        if not os.path.exists(path):
            cells[cell] = {"status": "MISSING", "path": path}
            continue
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        missing = [k for k in REQUIRED if k not in d]
        if missing:
            raise ValueError(f"{path}: missing {missing}; result is inadmissible")
        cells[cell] = {
            "status": "OK",
            "path": path,
            "nrmse_first_20": float(d["nrmse_first_20"]),
            "downsample": d.get("downsample"),
            "steps": d.get("steps"),
            "seed": d["seed"],
            "data": d["data"],
            "args": d["args"],
        }
    return cells


def compute_gains(cells):
    out = {"status": "OK", "cells": cells}
    if any(cells[c]["status"] != "OK" for c in CELLS):
        out["status"] = "UNTESTABLE"
        out["gains"] = None
        return out

    scs = cells["SC_scratch"]["nrmse_first_20"]
    scp = cells["SC_pretrained"]["nrmse_first_20"]
    mcs = cells["MC_scratch"]["nrmse_first_20"]
    mcp = cells["MC_partial"]["nrmse_first_20"]

    gain_sc = (scs - scp) / scs
    gain_mc = (mcs - mcp) / mcs
    out["gains"] = {
        "gain_SC": gain_sc,
        "gain_MC": gain_mc,
        "ratio": (gain_sc / gain_mc) if gain_mc > 0 else None,
        "ratio_undefined_reason": (None if gain_mc > 0 else
                                   "MC gain is not positive, so the SC/MC gain ratio has no meaning"),
        "C1_SC_beats_MC": scp < mcp,
        "C2_scratch_gap": abs(scs - mcs) / max(scs, mcs),
    }
    return out


EULER_CELLS = {
    "SC_pretrained": "euler_ft_sc",
    "SC_scratch": "euler_ft_sc_scratch",
    "MC_partial": "euler_ft_mc",
    "MC_scratch": "euler_ft_mc_scratch",
}


def euler_aggregate(results_dir, seeds=(0, 1, 2)):
    """Mean and seed spread per cell, then the gain ratio per seed and on the means."""
    cells, per_seed = {}, {}
    for cell, stem in EULER_CELLS.items():
        vals, paths = [], []
        for s in seeds:
            path = os.path.join(results_dir, f"{stem}_seed{s}.json")
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
            missing = [k for k in REQUIRED if k not in d]
            if missing:
                raise ValueError(f"{path}: missing {missing}; result is inadmissible")
            vals.append(float(d["nrmse_first_20"]))
            paths.append(path)
        if vals:
            mean = sum(vals) / len(vals)
            spread = (max(vals) - min(vals)) / 2 if len(vals) > 1 else 0.0
            cells[cell] = {"status": "OK", "n_seeds": len(vals), "mean": mean,
                           "spread": spread, "values": vals, "paths": paths}
        else:
            cells[cell] = {"status": "MISSING", "n_seeds": 0}

    out = {"seeds": list(seeds), "cells": cells, "status": "OK"}
    if any(cells[c]["status"] != "OK" for c in EULER_CELLS):
        out["status"] = "UNTESTABLE"
        out["gains"] = None
        return out

    for s_idx, s in enumerate(seeds):
        try:
            scs = cells["SC_scratch"]["values"][s_idx]
            scp = cells["SC_pretrained"]["values"][s_idx]
            mcs = cells["MC_scratch"]["values"][s_idx]
            mcp = cells["MC_partial"]["values"][s_idx]
        except IndexError:
            continue
        g_sc, g_mc = (scs - scp) / scs, (mcs - mcp) / mcs
        per_seed[s] = {"gain_SC": g_sc, "gain_MC": g_mc,
                       "ratio": (g_sc / g_mc) if g_mc > 0 else None}

    scs = cells["SC_scratch"]["mean"]
    scp = cells["SC_pretrained"]["mean"]
    mcs = cells["MC_scratch"]["mean"]
    mcp = cells["MC_partial"]["mean"]
    gain_sc, gain_mc = (scs - scp) / scs, (mcs - mcp) / mcs
    ratios = [v["ratio"] for v in per_seed.values() if v["ratio"] is not None]

    out["per_seed"] = per_seed
    out["gains"] = {
        "gain_SC": gain_sc,
        "gain_MC": gain_mc,
        "ratio": (gain_sc / gain_mc) if gain_mc > 0 else None,
        "ratio_undefined_reason": (None if gain_mc > 0 else
                                   "MC gain is not positive, so the SC/MC gain ratio has no meaning"),
        "ratio_spread": (max(ratios) - min(ratios)) / 2 if len(ratios) > 1 else 0.0,
        "C1_SC_beats_MC": scp < mcp,
        "C2_scratch_gap": abs(scs - mcs) / max(scs, mcs),
    }
    return out


def euler_main(args):
    seeds = (0, 1, 2)
    agg = euler_aggregate(args.results_dir, seeds)

    print(f"{'cell':18} {'mean nRMSE':>10} {'+/-':>7} {'n':>2}  status")
    for cell in EULER_CELLS:
        c = agg["cells"][cell]
        if c["status"] == "OK":
            print(f"{cell:18} {c['mean']:10.4f} {c['spread']:7.4f} {c['n_seeds']:2d}  OK")
        else:
            print(f"{cell:18} {'-':>10} {'-':>7} {0:2d}  {c['status']}")

    if agg["status"] == "OK":
        g = agg["gains"]
        print(f"\nSC gain {g['gain_SC'] * 100:6.2f}%")
        print(f"MC gain {g['gain_MC'] * 100:6.2f}%")
        if g["ratio"] is None:
            print(f"ratio   n/a  ({g['ratio_undefined_reason']})")
        else:
            print(f"ratio   {g['ratio']:6.2f}x  (+/- {g['ratio_spread']:.2f} over seeds)")
        print(f"C1 SC < MC: {g['C1_SC_beats_MC']}    C2 scratch gap: {g['C2_scratch_gap'] * 100:.1f}%")
        for s, v in agg["per_seed"].items():
            ratio = f"{v['ratio']:.2f}x" if v["ratio"] is not None else "n/a"
            print(f"  seed {s}: SC {v['gain_SC'] * 100:6.2f}%  MC {v['gain_MC'] * 100:6.2f}%  "
                  f"ratio {ratio}")
    else:
        print("\nUNTESTABLE: a cell is missing; no ratio computed.")

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(agg, fh, indent=2)
    print(f"wrote {args.out}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default="results/aggregate.json")
    ap.add_argument("--euler", action="store_true",
                    help="aggregate the euler extension over seeds instead of the shear-flow 2x2")
    args = ap.parse_args(argv)

    if args.euler:
        if args.out == "results/aggregate.json":
            args.out = "results/aggregate_euler.json"
        return euler_main(args)

    cells = load_results(args.results_dir)
    agg = compute_gains(cells)

    print(f"{'cell':18} {'nRMSE':>7} {'ds':>3}  status")
    for cell in CELLS:
        c = cells[cell]
        if c["status"] == "OK":
            print(f"{cell:18} {c['nrmse_first_20']:7.4f} {str(c['downsample']):>3}  OK")
        else:
            print(f"{cell:18} {'-':>7} {'-':>3}  {c['status']}")

    if agg["status"] == "OK":
        g = agg["gains"]
        print(f"\nSC gain {g['gain_SC'] * 100:6.2f}%   (paper 37.19%)")
        print(f"MC gain {g['gain_MC'] * 100:6.2f}%   (paper  8.43%)")
        if g["ratio"] is None:
            print(f"ratio   n/a   ({g['ratio_undefined_reason']})")
        else:
            print(f"ratio   {g['ratio']:6.2f}x   (paper  4.41x)")
        print(f"C1 SC < MC: {g['C1_SC_beats_MC']}    C2 scratch gap: {g['C2_scratch_gap'] * 100:.1f}%")
    else:
        print("\nUNTESTABLE: a cell is missing; no ratio computed.")

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(agg, fh, indent=2)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

