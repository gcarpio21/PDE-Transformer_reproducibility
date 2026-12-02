"""This file is fully AI generated, using DeepSeek V4.1 Flash 1017"""
import argparse
import json
import os

CELLS = [
    ("SC", "pretrained", "ft_sc"),
    ("SC", "scratch", "ft_sc_scratch"),
    ("MC", "partially pretrained", "ft_mc"),
    ("MC", "scratch", "ft_mc_scratch"),
]

def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)

def table_throughput(results_dir):
    rows = ["| configuration | steps | resolution | wall (s) | s / step |",
            "| :--- | ---: | :--- | ---: | ---: |"]
    for _, label, stem in CELLS:
        path = os.path.join(results_dir, stem + ".json")
        if not os.path.exists(path):
            rows.append(f"| {stem} | - | - | - | - |")
            continue
        d = load(path)
        wall = d.get("wall_seconds")
        steps = d.get("steps")
        ds = d.get("downsample")
        res = "256x512" if ds == 1 else ("128x256" if ds == 2 else "?")
        per = f"{wall / steps:.2f}" if wall and steps else "-"
        rows.append(f"| {stem} | {steps} | {res} | {round(wall) if wall else '-'} | {per} |")
    return "\n".join(rows)

def table_zeroshot(results_dir):
    path = os.path.join(results_dir, "zs_sc.json")
    rows = ["| model | resolution | nRMSE first-20 | zero predictor |",
            "| :--- | :--- | ---: | ---: |"]
    if not os.path.exists(path):
        rows.append("| SC zero-shot | - | - | 1.0 |")
        return "\n".join(rows)
    d = load(path)
    ds = d.get("downsample")
    res = "256x512" if ds == 1 else ("128x256" if ds == 2 else "?")
    rows.append(f"| SC zero-shot | {res} | {d['nrmse_first_20']:.4f} | 1.0 |")
    rows.append("")
    rows.append("_The paper reports no zero-shot number; nRMSE is on a 0-1 scale "
                "where the zero predictor is 1.0 by Eq. 4._")
    return "\n".join(rows)

def table_finetune(aggregate_path):
    if not os.path.exists(aggregate_path):
        return "| configuration | nRMSE first-20 | gain |\n| :--- | ---: | ---: |\n| _no aggregate.json_ | - | - |"
    agg = load(aggregate_path)
    if agg.get("status") != "OK":
        return "| configuration | nRMSE first-20 | gain |\n| :--- | ---: | ---: |\n| _UNTESTABLE_ | - | - |"

    cells, gains = agg["cells"], agg["gains"]
    rows = ["| representation | initialisation | nRMSE first-20 | gain vs scratch |",
            "| :--- | :--- | ---: | ---: |"]
    for rep, label, stem in CELLS:
        key = {"ft_sc": "SC_pretrained", "ft_sc_scratch": "SC_scratch",
               "ft_mc": "MC_partial", "ft_mc_scratch": "MC_scratch"}[stem]
        val = cells[key]["nrmse_first_20"]
        if label == "scratch":
            gain = "-"
        else:
            gain = f"{gains['gain_SC'] * 100:.2f}%" if rep == "SC" else f"{gains['gain_MC'] * 100:.2f}%"
        rows.append(f"| {rep} | {label} | {val:.4f} | {gain} |")
    rows.append("")
    if gains.get("ratio") is None:
        rows.append(f"**SC/MC gain ratio undefined** ({gains.get('ratio_undefined_reason')}). "
                    "MC is partially pretrained: input conv and output projection "
                    "expanded 2->4, +58,400 params (0.176% of 33.19M).")
    else:
        rows.append(f"**SC/MC gain ratio: {gains['ratio']:.2f}x** (paper 4.41x). "
                    "MC is partially pretrained: input conv and output projection "
                    "expanded 2->4, +58,400 params (0.176% of 33.19M).")
    return "\n".join(rows)

def table_euler(path):
    if not os.path.exists(path):
        return "| representation | initialisation | nRMSE first-20 (mean) | +/- | gain |\n| :--- | :--- | ---: | ---: | ---: |\n| _no aggregate_euler.json_ | - | - | - | - |"
    agg = load(path)
    if agg.get("status") != "OK":
        return "| representation | initialisation | nRMSE first-20 (mean) | +/- | gain |\n| :--- | :--- | ---: | ---: | ---: |\n| _UNTESTABLE_ | - | - | - | - |"

    cells, gains = agg["cells"], agg["gains"]
    rows = ["| representation | initialisation | nRMSE first-20 (mean) | +/- | gain |",
            "| :--- | :--- | ---: | ---: | ---: |"]
    for rep, label, key in (("SC", "pretrained", "SC_pretrained"),
                            ("SC", "scratch", "SC_scratch"),
                            ("MC", "partially pretrained", "MC_partial"),
                            ("MC", "scratch", "MC_scratch")):
        c = cells[key]
        gain = "-" if label == "scratch" else (
            f"{gains['gain_SC'] * 100:.2f}%" if rep == "SC" else f"{gains['gain_MC'] * 100:.2f}%")
        rows.append(f"| {rep} | {label} | {c['mean']:.4f} | {c['spread']:.4f} | {gain} |")
    rows.append("")
    if gains.get("ratio") is None:
        rows.append(f"**euler gains: SC {gains['gain_SC'] * 100:.2f}%, MC "
                    f"{gains['gain_MC'] * 100:.2f}%; the SC/MC gain ratio is undefined "
                    f"({gains.get('ratio_undefined_reason')}).** "
                    f"C1 SC < MC: {gains['C1_SC_beats_MC']}. "
                    "256x256, 400 steps, accum 4, lr 5e-6; MC expanded 2->5 (+87,600 params, D7/D9).")
    else:
        rows.append(f"**euler SC/MC gain ratio: {gains['ratio']:.2f}x "
                    f"(+/- {gains['ratio_spread']:.2f} over seeds {agg['seeds']})**. "
                    f"C1 SC < MC: {gains['C1_SC_beats_MC']}. "
                    "256x256, 400 steps, accum 4, lr 5e-6; MC expanded 2->5 (+87,600 params, D7/D9).")
    return "\n".join(rows)

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default="results/tables.md")
    args = ap.parse_args(argv)

    parts = [
        "## Table I - throughput\n\n" + table_throughput(args.results_dir),
        "## Table II - zero-shot\n\n" + table_zeroshot(args.results_dir),
        "## Table III - fine-tune factorial\n\n"
        + table_finetune(os.path.join(args.results_dir, "aggregate.json")),
        "## Table IV - euler extension (X2, never-seen channel set)\n\n"
        + table_euler(os.path.join(args.results_dir, "aggregate_euler.json")),
    ]
    text = "\n\n".join(parts) + "\n"

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)
    print(f"wrote {args.out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
