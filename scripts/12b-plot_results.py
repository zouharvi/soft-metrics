import argparse
import json
import os

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

SIZES = {10000: "10k", 20000: "20k", 0: "Full"}
SEEDS = [0, 1, 2]
BASELINE = "ce_finetune"
METHODS = {
    "mix_finetune": ("CE + soft ChrF (ours)", "#2a78d6"),
    "soft_finetune": ("Soft ChrF alone", "#7fb2ec"),
    "wang_ce": ("CE + Wang", "#7fd8b4"),
    "zhukov_ce": ("CE + Zhukov", "#1baf7a"),
    "casas_ce": ("CE + Casas", "#0b6b49"),
}
ONE_SEED = {"wang_ce", "casas_ce"}
METRICS = {
    "chrf": ("ChrF", "+.1f"),
    "bleu": ("BLEU", "+.1f"),
    "comet": ("COMET", "+.3f"),
}


def load_score(run: str, size: int, seed: int, metric: str, args) -> float:
    path = os.path.join(args.runs_dir, f"{run}_n{size}_seed{seed}", "results.json")
    with open(path) as f:
        return json.load(f)["test"][metric]


def seed_gains(method: str, size: int, args) -> list[float]:
    return [
        load_score(method, size, seed, args.metric, args)
        - load_score(BASELINE, size, seed, args.metric, args)
        for seed in ([0] if method in ONE_SEED else SEEDS)
    ]


def plot(args):
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.size"] = 9
    name, number_format = METRICS[args.metric]
    fig, ax = plt.subplots(figsize=(3.3, 2.7), layout="constrained")
    width = 0.8 / len(METHODS)
    for m, (method, (label, color)) in enumerate(METHODS.items()):
        offset = (m - (len(METHODS) - 1) / 2) * width
        for x, size in enumerate(SIZES):
            if method in ONE_SEED and size == 0:
                continue
            gains = seed_gains(method, size, args)
            mean = sum(gains) / len(gains)
            ax.bar(
                x + offset,
                mean,
                width * 0.9,
                color=color,
                label=label if x == 0 else None,
            )
            if len(gains) > 1:
                ax.errorbar(
                    x + offset,
                    mean,
                    yerr=[[mean - min(gains)], [max(gains) - mean]],
                    color="black",
                    linewidth=0.7,
                    capsize=1.5,
                    capthick=0.7,
                )
            ax.annotate(
                format(mean, number_format),
                (x + offset, max(gains) if mean > 0 else min(gains)),
                xytext=(0, 2 if mean > 0 else -2),
                textcoords="offset points",
                ha="center",
                va="bottom" if mean > 0 else "top",
                fontsize=5.5,
            )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.margins(y=0.12)
    ax.set_xticks(range(len(SIZES)), list(SIZES.values()))
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Training sentences")
    ax.set_ylabel(f"{name} gain over CE")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.grid(axis="y", linewidth=0.4, color="#dddddd")
    ax.set_axisbelow(True)
    (mix, soft, wang, zhukov, casas), (mix_l, soft_l, wang_l, zhukov_l, casas_l) = (
        ax.get_legend_handles_labels()
    )
    fig.legend(
        [mix, wang, soft, zhukov, Patch(visible=False), casas],
        [mix_l, wang_l, soft_l, zhukov_l, "", casas_l],
        loc="outside lower center",
        ncol=3,
        frameon=False,
        fontsize=7,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=0.9,
    )
    return fig


def main(args):
    os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")
    os.makedirs(args.out_dir, exist_ok=True)
    fig = plot(args)
    for ext in ["svg", "pdf"]:
        fig.savefig(os.path.join(args.out_dir, f"gain_{args.metric}.{ext}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric", choices=list(METRICS), default="chrf")
    parser.add_argument("--runs-dir", default="computed/toy_outputs/12b_baselines")
    parser.add_argument("--out-dir", default="computed/toy_outputs/12b_plots")
    main(parser.parse_args())
