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

from soft_metrics.compute import (
    APPROX,
    hard_chrf,
    hard_chrf_expected,
    reinforce_grad,
    soft_chrf,
)
from soft_metrics.utils import Item, get_data_default, mean_and_ci, str_to_tensor

SOFT_METHODS = ["soft_upper", "soft_center", "soft_lower"]
BASELINE_METHODS = {
    "random": ["reinforce_10", "reinforce_100", "reinforce_1000"],
    "reorder": ["ce"],
}
CURVE_KEYS = ["time", "chrf_argmax", "chrf_expected", "changed"]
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
    ref = " ".join(item.ref.split())
    vocab = sorted(set(ref))
    words = ref.split()
    random.Random(item_i).shuffle(words)
    start = " ".join(words)

    torch.manual_seed(item_i)
    init = {
        "random": torch.randn(len(ref), len(vocab)),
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
    with multiprocessing.Pool(
        args.workers, initializer=torch.set_num_threads, initargs=(1,)
    ) as pool:
        outputs = list(
            tqdm.tqdm(
                pool.imap(
                    functools.partial(run_item, methods=methods, args=args),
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


def plot_curve(ax, x: list, res: dict, key: str, label: str):
    mean = torch.tensor(res[key])
    ci = torch.tensor(res[f"{key}_ci"])
    ax.plot(x, mean, label=label)
    ax.fill_between(x, mean - ci, mean + ci, alpha=0.2, linewidth=0)


def plot(results: dict, args: argparse.Namespace):
    steps = list(range(0, args.steps + 1, args.eval_every))
    plt.rcParams["font.family"] = "serif"
    _, axs = plt.subplots(1, 4, figsize=(14, 3))
    for method, res in results["random"].items():
        plot_curve(axs[0], steps, res, "chrf_argmax", method)
        plot_curve(axs[1], res["time"], res, "chrf_argmax", method)
    for method, res in results["reorder"].items():
        plot_curve(axs[2], steps, res, "chrf_argmax", method)
        plot_curve(axs[3], steps, res, "changed", method)

    axs[1].set_xscale("log")
    for ax, xlabel, ylabel in zip(
        axs,
        ["Step", "Time (s)", "Step", "Step"],
        [r"hard-ChrF $\uparrow$"] * 3 + ["Changed characters"],
    ):
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
    axs[1].legend(fontsize=7, frameon=False)
    axs[3].legend(fontsize=7, frameon=False)

    plt.tight_layout()
    for ext in ["svg", "pdf"]:
        plt.savefig(os.path.join(args.out_dir, f"plot.{ext}"))
    plt.show()


def main(args: argparse.Namespace):
    os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")
    random.seed(args.seed)
    data = random.Random(args.seed).sample(get_data_default(), k=args.items)
    methods = {
        setting: baselines + SOFT_METHODS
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
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--init-scale", type=float, default=5.0)
    parser.add_argument("--expected-samples", type=int, default=100)
    parser.add_argument("--threshold", type=float, default=50.0)
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="computed/toy_outputs/12a")
    main(parser.parse_args())
