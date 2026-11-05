import argparse
import functools
import json
import multiprocessing
import os
import random
import time
from typing import cast

import matplotlib.pyplot as plt
import torch
import tqdm
from matplotlib.legend_handler import HandlerTuple

from soft_metrics.compute import (
    APPROX,
    hard_bleu,
    hard_chrf,
    hard_chrf_expected,
    reinforce_grad,
    soft_chrf,
)
from soft_metrics.compute_baselines import (
    casas_loss,
    soft_dtw_loss,
    wang_loss,
    zhukov_loss,
)
from soft_metrics.utils import Item, get_data_default, mean_and_ci, str_to_tensor

SOFT_METHODS = ["soft_upper", "soft_center", "soft_lower"]
BASELINE_LOSSES = {
    "zhukov": zhukov_loss,
    "casas": casas_loss,
    "wang": wang_loss,
    "soft_dtw": soft_dtw_loss,
}
BASELINE_METHODS = {
    "random": ["reinforce_10", "reinforce_100", "reinforce_1000", "ce", *BASELINE_LOSSES],
    "reorder": ["reinforce_1000", "ce", *BASELINE_LOSSES],
}
METHOD_STYLES = {
    "soft_upper": ("#7fb2ec", "-"),
    "soft_center": ("#2a78d6", "-"),
    "soft_lower": ("#174a8c", "-"),
    "reinforce_10": ("#f3aaa9", "--"),
    "reinforce_100": ("#e34948", "--"),
    "reinforce_1000": ("#a32120", "--"),
    "ce": ("black", "--"),
    "wang": ("#7fd8b4", ":"),
    "zhukov": ("#1baf7a", ":"),
    "casas": ("#0b6b49", ":"),
    "soft_dtw": ("#eda100", ":"),
}
LEGEND_GROUPS = {
    "Soft ChrF": {"soft_upper": "upper", "soft_center": "center", "soft_lower": "lower"},
    "REINFORCE": {"reinforce_10": "×10", "reinforce_100": "×100", "reinforce_1000": "×1k"},
    "BLEU losses": {"wang": "Wang", "zhukov": "Zhukov", "casas": "Casas"},
    "Soft-DTW": {"soft_dtw": ""},
    "Cross-entropy": {"ce": ""},
}
PLOTS = {
    "plot_start_random_distribution": (
        "random",
        [("step", "chrf_argmax"), ("time", "chrf_argmax")],
    ),
    "plot_start_reordered_reference": (
        "reorder",
        [("step", "chrf_argmax"), ("step", "changed")],
    ),
    "plot_start_random_distribution_bleu": (
        "random",
        [("step", "bleu_argmax"), ("time", "bleu_argmax")],
    ),
    "plot_start_reordered_reference_bleu": (
        "reorder",
        [("step", "bleu_argmax"), ("step", "changed")],
    ),
}
AXIS_LABELS = {
    "step": "Step",
    "time": "Time (s)",
    "chrf_argmax": r"hard-ChrF $\uparrow$",
    "bleu_argmax": r"hard-BLEU $\uparrow$",
    "changed": "Changed characters",
}
LENGTH_LABELS = ["20% shorter", "Same length", "20% longer"]
CURVE_KEYS = ["time", "chrf_argmax", "bleu_argmax", "chrf_expected", "changed"]
ITEM_KEYS = ["hyp", "steps_to_threshold", "time_to_threshold"]


def decode(indices: list[int], vocab: list[str]) -> str:
    return "".join(vocab[i] for i in indices)


def optimize(
    logits: torch.Tensor,
    ref: str,
    vocab: list[str],
    method: str,
    args: argparse.Namespace,
) -> dict:
    ref_tensor = str_to_tensor(ref, vocab)
    logits = logits.clone().requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=args.lr)
    start = decode(logits.argmax(-1).tolist(), vocab)
    history = {key: [] for key in CURVE_KEYS}
    elapsed = 0.0

    def record() -> str:
        with torch.no_grad():
            probs = logits.softmax(-1)
            hyp = decode(probs.argmax(-1).tolist(), vocab)
            history["time"].append(elapsed)
            history["chrf_argmax"].append(hard_chrf(hyp, ref) * 100)
            history["bleu_argmax"].append(hard_bleu(hyp, ref) * 100)
            history["chrf_expected"].append(
                hard_chrf_expected(probs, ref_tensor, samples=args.expected_samples)
                * 100
            )
            history["changed"].append(sum(a != b for a, b in zip(hyp, start)))
        return hyp

    hyp = record()
    for step in range(1, args.steps + 1):
        start_t = time.perf_counter()
        opt.zero_grad()
        probs = logits.softmax(-1)
        if method == "ce":
            torch.nn.functional.cross_entropy(logits, ref_tensor.argmax(-1)).backward()
        elif method in SOFT_METHODS:
            approx = cast(APPROX, method.removeprefix("soft_"))
            (-soft_chrf(probs, ref_tensor, approx=approx)).backward()
        elif method in BASELINE_LOSSES:
            BASELINE_LOSSES[method](probs, ref_tensor).backward()
        else:
            logits.grad = -reinforce_grad(
                probs.detach(),
                lambda s: hard_chrf(decode(s.tolist(), vocab), ref),
                int(method.removeprefix("reinforce_")),
            )
        opt.step()
        elapsed += time.perf_counter() - start_t
        if step % args.eval_every == 0:
            hyp = record()

    reached = next(
        (i for i, c in enumerate(history["chrf_argmax"]) if c >= args.threshold), None
    )
    history["hyp"] = hyp
    history["steps_to_threshold"] = (
        None if reached is None else reached * args.eval_every
    )
    history["time_to_threshold"] = None if reached is None else history["time"][reached]
    return history


def run_item(
    indexed_item: tuple[int, Item],
    methods: dict[str, list[str]],
    args: argparse.Namespace,
) -> dict:
    item_i, item = indexed_item
    ref = item.ref
    vocab = sorted(set(ref))
    words = ref.split()
    random.Random(item_i).shuffle(words)
    start = " ".join(words)

    torch.manual_seed(item_i)
    init = {
        "random": torch.randn(round(len(ref) * args.length_factor), len(vocab)),
        "reorder": str_to_tensor(start, vocab) * args.init_scale,
    }
    return {
        "ref": ref,
        "start": start,
        "runs": {
            setting: {
                method: optimize(init[setting], ref, vocab, method, args)
                for method in ms
            }
            for setting, ms in methods.items()
        },
    }


def run_and_save(
    indexed_item: tuple[int, Item],
    methods: dict[str, list[str]],
    args: argparse.Namespace,
) -> dict:
    path = os.path.join(args.out_dir, "items", f"{indexed_item[0]}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    output = run_item(indexed_item, methods, args)
    with open(f"{path}.tmp", "w") as f:
        json.dump(output, f, ensure_ascii=False)
    os.replace(f"{path}.tmp", path)
    return output


def aggregate(histories: list[dict]) -> dict:
    out = {}
    for key in CURVE_KEYS:
        stats = [mean_and_ci(list(v)) for v in zip(*(h[key] for h in histories))]
        out[key] = [m for m, _ in stats]
        out[f"{key}_ci"] = [ci for _, ci in stats]
    for key in ITEM_KEYS:
        out[key] = [h[key] for h in histories]
    return out


def run(data: list[Item], methods: dict[str, list[str]], args: argparse.Namespace):
    os.makedirs(os.path.join(args.out_dir, "items"), exist_ok=True)
    with multiprocessing.Pool(
        args.workers, initializer=torch.set_num_threads, initargs=(1,)
    ) as pool:
        outputs = list(
            tqdm.tqdm(
                pool.imap(
                    functools.partial(run_and_save, methods=methods, args=args),
                    enumerate(data),
                ),
                total=len(data),
            )
        )

    results = {
        "items": {
            "ref": [o["ref"] for o in outputs],
            "start": [o["start"] for o in outputs],
        }
    }
    for setting, ms in methods.items():
        results[setting] = {
            method: aggregate([o["runs"][setting][method] for o in outputs])
            for method in ms
        }
    return results


def plot_curve(ax, x: list, res: dict, key: str, method: str, start: int = 0):
    color, linestyle = METHOD_STYLES[method]
    x = x[start:]
    mean = torch.tensor(res[key][start:])
    ci = torch.tensor(res[f"{key}_ci"][start:])
    ax.plot(x, mean, label=method, color=color, linestyle=linestyle)
    ax.fill_between(x, mean - ci, mean + ci, color=color, alpha=0.2, linewidth=0)


def legend_entries(ax) -> tuple[list, list[str]]:
    handles, methods = ax.get_legend_handles_labels()
    lines = dict(zip(methods, handles))
    entries, labels = [], []
    for name, members in LEGEND_GROUPS.items():
        present = [m for m in members if m in lines]
        if present:
            detail = ", ".join(members[m] for m in present)
            entries.append(tuple(lines[m] for m in present))
            labels.append(f"{name} ({detail})" if detail else name)
    return entries, labels


def draw_panel(ax, results: dict, steps: list[int], x_key: str, y_key: str):
    for method in [m for m in METHOD_STYLES if m in results]:
        res = results[method]
        plot_curve(
            ax,
            steps if x_key == "step" else res[x_key],
            res,
            y_key,
            method,
            start=1 if x_key == "time" else 0,
        )
    if x_key == "time":
        ax.set_xscale("log")
    if y_key == "bleu_argmax":
        ax.set_yscale("symlog", linthresh=1)
        ax.set_yticks([0, 1, 10, 100], ["0", "1", "10", "100"])
        ax.set_ylim(bottom=0)
    ax.set_xlabel(AXIS_LABELS[x_key])
    ax.set_ylabel(AXIS_LABELS[y_key])
    ax.spines[["top", "right"]].set_visible(False)


def save_figure(fig, ax, name: str, args: argparse.Namespace):
    fig.legend(
        *legend_entries(ax),
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)},
        handlelength=3.5,
        fontsize=8.5,
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    for ext in ["svg", "pdf"]:
        fig.savefig(os.path.join(args.out_dir, f"{name}.{ext}"))


def plot(results: dict, args: argparse.Namespace):
    num_evals = len(
        next(m for s in BASELINE_METHODS for m in results[s].values())["chrf_argmax"]
    )
    steps = [i * args.eval_every for i in range(num_evals)]
    plt.rcParams["font.family"] = "serif"
    for name, (setting, panels) in PLOTS.items():
        fig, axs = plt.subplots(1, len(panels), figsize=(7, 2.6), layout="constrained")
        for ax, (x_key, y_key) in zip(axs, panels):
            draw_panel(ax, results[setting], steps, x_key, y_key)
        save_figure(fig, axs[0], name, args)
    plt.show()


def average_runs(runs: list[dict]) -> dict:
    averaged = {}
    for method in [m for m in METHOD_STYLES if m != "ce"]:
        present = [run[method] for run in runs if method in run]
        if present:
            averaged[method] = {
                key: [sum(values) / len(values) for values in zip(*(r[key] for r in present))]
                for name in ["time", "chrf_argmax", "bleu_argmax"]
                for key in [name, f"{name}_ci"]
            }
    return averaged


def plot_lengths(args: argparse.Namespace):
    runs = []
    for out_dir in args.length_runs:
        with open(os.path.join(out_dir, "results.json")) as f:
            runs.append(json.load(f)["random"])
    averaged = average_runs(runs)
    steps = [
        i * args.eval_every for i in range(len(averaged["soft_center"]["chrf_argmax"]))
    ]
    plt.rcParams["font.family"] = "serif"
    os.makedirs(args.out_dir, exist_ok=True)
    for y_key, suffix in [("chrf_argmax", ""), ("bleu_argmax", "_bleu")]:
        fig, axs = plt.subplots(1, 2, figsize=(7, 2.6), layout="constrained")
        for ax, x_key in zip(axs, ["step", "time"]):
            draw_panel(ax, averaged, steps, x_key, y_key)
        save_figure(fig, axs[0], f"lengths_average{suffix}", args)
        fig, axs = plt.subplots(
            1, len(runs), figsize=(7, 2.6), sharey=True, layout="constrained"
        )
        for ax, run, label in zip(axs, runs, LENGTH_LABELS):
            draw_panel(ax, run, steps, "step", y_key)
            ax.set_title(label, fontsize=10)
            ax.label_outer()
        save_figure(fig, axs[1], f"lengths_panels{suffix}", args)


def merge_results(out_dirs: list[str]) -> dict:
    runs = []
    for out_dir in out_dirs:
        with open(os.path.join(out_dir, "results.json")) as f:
            runs.append(json.load(f))
    assert all(r["items"] == runs[0]["items"] for r in runs), "Different items"
    return {"items": runs[0]["items"]} | {
        setting: {m: res for r in runs for m, res in r[setting].items()}
        for setting in BASELINE_METHODS
    }


def main(args: argparse.Namespace):
    os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")
    if args.plot_lengths:
        plot_lengths(args)
        return
    if args.plot_only:
        with open(os.path.join(args.out_dir, "results.json")) as f:
            plot(json.load(f), args)
        return

    if args.merge:
        results = merge_results(args.merge)
    else:
        data = random.Random(args.seed).sample(
            get_data_default(cleaned=True), k=args.items
        )
        methods = {
            setting: [
                m
                for m in SOFT_METHODS + baselines
                if m in args.methods and setting in args.settings
            ]
            for setting, baselines in BASELINE_METHODS.items()
        }
        results = run(data, methods, args)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    plot(results, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=int, default=200)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(METHOD_STYLES),
        default=[m for m in METHOD_STYLES if m not in BASELINE_LOSSES],
    )
    parser.add_argument(
        "--settings",
        nargs="+",
        choices=list(BASELINE_METHODS),
        default=list(BASELINE_METHODS),
    )
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--init-scale", type=float, default=5.0)
    parser.add_argument("--length-factor", type=float, default=1.0)
    parser.add_argument("--expected-samples", type=int, default=100)
    parser.add_argument("--threshold", type=float, default=50.0)
    parser.add_argument(
        "--workers",
        type=int,
        default=len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count(),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="computed/toy_outputs/12a")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--merge", nargs="+", default=[])
    parser.add_argument("--plot-lengths", action="store_true")
    parser.add_argument(
        "--length-runs",
        nargs=len(LENGTH_LABELS),
        default=[
            "computed/toy_outputs/12a_length_0.8_all",
            "computed/toy_outputs/12a_final_r1000",
            "computed/toy_outputs/12a_length_1.2_all",
        ],
    )
    args = parser.parse_args()
    if args.steps % args.eval_every != 0:
        parser.error("--steps must be a multiple of --eval-every")
    if args.length_factor != 1 and ("ce" in args.methods or "reorder" in args.settings):
        parser.error("--length-factor needs --settings random and no ce")
    main(args)
