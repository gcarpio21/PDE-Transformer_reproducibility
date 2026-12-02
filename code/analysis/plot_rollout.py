"""This file is fully AI generated, using DeepSeek V4.1 Flash 1017"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = [
    ("zs_sc.json", "SC zero-shot", "k", "--"),
    ("ft_sc.json", "SC pretrained", "C0", "-"),
    ("ft_sc_scratch.json", "SC scratch", "C0", ":"),
    ("ft_mc.json", "MC partially pretrained", "C1", "-"),
    ("ft_mc_scratch.json", "MC scratch", "C1", ":"),
]

SERIES_EULER = [
    ("zs_euler_sc.json", "SC zero-shot (euler)", "k", "--"),
    ("euler_ft_sc_seed0.json", "SC pretrained (euler)", "C0", "-"),
    ("euler_ft_sc_scratch_seed0.json", "SC scratch (euler)", "C0", ":"),
    ("euler_ft_mc_seed0.json", "MC partially pretrained (euler)", "C1", "-"),
    ("euler_ft_mc_scratch_seed0.json", "MC scratch (euler)", "C1", ":"),
]

def plot_curves(series, out_path, zero_anchor=True):
    fig, ax = plt.subplots(figsize=(3.5, 2.6), dpi=300)
    for label, values, color, style in series:
        ax.plot(range(1, len(values) + 1), values, color=color, linestyle=style,
                linewidth=1.2, label=label)
    if zero_anchor:
        ax.axhline(1.0, color="grey", linewidth=0.8, linestyle="-.")
        ax.text(1, 1.02, "zero predictor", fontsize=6, color="grey")
    ax.set_xlabel("rollout step", fontsize=8)
    ax.set_ylabel("nRMSE (Eq. 4)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_xlim(1, 20)
    ax.set_ylim(0, None)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default="results/fig_rollout.png")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--euler", action="store_true",
                    help="plot the euler extension instead of the shear-flow matrix")
    args = ap.parse_args(argv)

    if args.euler and args.out == "results/fig_rollout.png":
        args.out = "results/fig_rollout_euler.png"

    series = []
    for stem, label, color, style in (SERIES_EULER if args.euler else SERIES):
        path = os.path.join(args.results_dir, stem)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        curve = d.get("nrmse_per_step")
        if not curve:
            continue
        series.append((label, curve[:20], color, style))
        print(f"{label:26} first-20 {d['nrmse_first_20']:.4f}  ds={d.get('downsample', '?')}")

    if not series:
        print("no result JSONs with nrmse_per_step found")
        return 1

    plot_curves(series, args.out)
    print(f"wrote {args.out}")

    if args.csv:
        import csv
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["step"] + [s[0] for s in series])
            for i in range(20):
                w.writerow([i + 1] + [s[1][i] for s in series])
        print(f"wrote {args.csv}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
