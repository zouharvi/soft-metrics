import argparse
import json
import os

import matplotlib.pyplot as plt

OURS = "#2a78d6"
OTHER = "#52514e"
BASELINES = {
    "Soft BLEU (Wang, Zhukov, Casas)": {
        "wang": "#7fd8b4",
        "zhukov": "#1baf7a",
        "casas": "#0b6b49",
    },
    "Soft-DTW": {"soft_dtw": "#eda100"},
    "REINFORCE (×100, ×1k)": {"reinforce_100": "#e34948", "reinforce_1000": "#a32120"},
}
GROUPS = {
    "source": (
        "Find the source word that caused an error",
        {
            "Cross-entropy gradient": {"ce": OTHER},
            "Soft ChrF gradient (ours)": {"soft_log_path_center": OURS},
            "Attention": {"attention": OTHER},
            "Random": {"random": OTHER},
            "Tokens per word": {"length": OTHER},
        }
        | BASELINES,
    ),
    "output": (
        "Find the wrong word in the translation",
        {
            "Soft match score (ours)": {"match_path_center": OURS},
            "Soft ChrF gradient (ours)": {"soft_path_center": OURS},
            "Tokens per word": {"length": OTHER},
            "Occlusion": {"occlusion": OTHER},
            "Random": {"random": OTHER},
        }
        | BASELINES,
    ),
}


def draw_row(ax, y: float, methods: dict[str, str], scores: dict):
    height = 0.75 / len(methods)
    for i, (method, color) in enumerate(methods.items()):
        position = y + 0.375 - height * (i + 0.5)
        mean = scores[f"{method}_mrr"]
        ax.barh(position, mean, height=height * 0.9, color=color)
        ax.errorbar(
            mean,
            position,
            xerr=scores[f"{method}_mrr_ci"],
            color="black",
            linewidth=0.6,
            capsize=1 if len(methods) > 1 else 1.5,
        )


def plot(summary: dict):
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.size"] = 8
    fig, axs = plt.subplots(
        2, 1, figsize=(3.3, 4.1), sharex=True, layout="constrained"
    )
    for ax, (side, (title, rows)) in zip(axs, GROUPS.items()):
        scores = summary[side]["all"]
        ranked = sorted(rows, key=lambda r: max(scores[f"{m}_mrr"] for m in rows[r]))
        for y, row in enumerate(ranked):
            draw_row(ax, y, rows[row], scores)
        ax.set_yticks(range(len(ranked)), ranked, fontsize=7.5)
        for label in ax.get_yticklabels():
            if "(ours)" in label.get_text():
                label.set_fontweight("bold")
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, len(ranked) - 0.4)
        ax.annotate(
            title,
            xy=(0.01, 1.04),
            xycoords=("figure fraction", "axes fraction"),
            fontsize=8.5,
            fontweight="bold",
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", linewidth=0.4, color="#dddddd")
        ax.set_axisbelow(True)
    axs[-1].set_xlim(left=0)
    axs[-1].xaxis.set_major_locator(plt.MultipleLocator(0.1))
    axs[-1].set_xlabel(r"Mean reciprocal rank $\uparrow$", loc="right")
    return fig


def main(args):
    os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")
    with open(os.path.join(args.run_dir, "summary.json")) as f:
        fig = plot(json.load(f))
    os.makedirs(args.out_dir, exist_ok=True)
    name = os.path.basename(args.run_dir.rstrip("/"))
    for ext in ["svg", "pdf"]:
        fig.savefig(os.path.join(args.out_dir, f"{name}.{ext}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="computed/toy_outputs/12c_eval_baselines")
    parser.add_argument("--out-dir", default="computed/toy_outputs/12c_plots")
    main(parser.parse_args())
