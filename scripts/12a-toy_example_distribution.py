import argparse
import functools
import json
import multiprocessing
import os
import random
import time

import torch
import tqdm

from soft_metrics.compute_others import casas_loss, wang_loss, zhukov_loss
from soft_metrics.compute_toy import (
    hard_bleu,
    hard_chrf,
    hard_rouge,
    reinforce_grad,
    soft_bleu,
    soft_chrf,
    soft_rouge,
)
from soft_metrics.utils import Item, get_data_default, mean_and_ci, str_to_tensor

SOFT_METRICS = {"chrf": soft_chrf, "bleu": soft_bleu, "rouge": soft_rouge}
HARD_METRICS = {"chrf": hard_chrf, "bleu": hard_bleu, "rouge": hard_rouge}
SOFT_METHODS = {
    f"soft_{name}_{approx}": (metric, approx)
    for name, metric in SOFT_METRICS.items()
    for approx in ["upper", "center", "lower"]
}
BASELINE_LOSSES = {"zhukov": zhukov_loss, "casas": casas_loss, "wang": wang_loss}
REINFORCE_METHODS = {
    f"reinforce_{name}_{samples}": (metric, samples)
    for name, metric in HARD_METRICS.items()
    for samples in [100, 1000]
}
METHODS = [*SOFT_METHODS, *BASELINE_LOSSES, *REINFORCE_METHODS]
RESULT_KEYS = [*HARD_METRICS, "time"]


def separator(method: str) -> str:
    return "" if "chrf" in method else " "


def decode(indices: list[int], vocab: list[str], sep: str) -> str:
    return sep.join(vocab[i] for i in indices)


def optimize(
    init: torch.Tensor,
    tokens: list[str],
    vocab: list[str],
    ref: str,
    method: str,
    args: argparse.Namespace,
) -> dict:
    sep = separator(method)
    ref_tensor = str_to_tensor(tokens, vocab)
    logits = init.clone().requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=args.lr)
    elapsed = 0.0
    for _ in range(args.steps):
        start_t = time.perf_counter()
        opt.zero_grad()
        probs = logits.softmax(-1)
        if method in SOFT_METHODS:
            metric, approx = SOFT_METHODS[method]
            (-metric(probs, ref_tensor, approx=approx)).backward()
        elif method in BASELINE_LOSSES:
            BASELINE_LOSSES[method](probs, ref_tensor).backward()
        else:
            reward, samples = REINFORCE_METHODS[method]
            logits.grad = -reinforce_grad(
                probs.detach(),
                lambda s, reward=reward: reward(decode(s.tolist(), vocab, sep), ref),
                samples,
            )
        opt.step()
        elapsed += time.perf_counter() - start_t
    hyp = decode(logits.argmax(-1).tolist(), vocab, sep)
    return {"hyp": hyp, "time": elapsed} | {
        name: metric(hyp, ref) * 100 for name, metric in HARD_METRICS.items()
    }


def run_item(
    indexed_item: tuple[int, Item], methods: list[str], args: argparse.Namespace
) -> dict:
    item_i, item = indexed_item
    ref = item.ref
    tokens = {"": list(ref), " ": ref.split()}
    vocabs = {sep: sorted(set(units)) for sep, units in tokens.items()}
    torch.manual_seed(item_i)
    inits = {
        (factor, sep): torch.randn(round(len(units) * factor), len(vocabs[sep]))
        for factor in args.length_factors
        for sep, units in tokens.items()
    }
    return {
        "ref": ref,
        "runs": {
            str(factor): {
                method: optimize(
                    inits[factor, separator(method)],
                    tokens[separator(method)],
                    vocabs[separator(method)],
                    ref,
                    method,
                    args,
                )
                for method in methods
            }
            for factor in args.length_factors
        },
    }


def run_and_save(
    indexed_item: tuple[int, Item], methods: list[str], args: argparse.Namespace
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


def check_settings(args: argparse.Namespace):
    settings = {k: v for k, v in vars(args).items() if k not in ["workers", "out_dir"]}
    path = os.path.join(args.out_dir, "settings.json")
    if os.path.exists(path):
        with open(path) as f:
            if json.load(f) != settings:
                raise ValueError(f"Settings differ from the runs in {args.out_dir}")
    with open(path, "w") as f:
        json.dump(settings, f)


def summarize(outputs: list[dict], methods: list[str]) -> dict:
    return {
        method: {
            key: mean_and_ci(
                [
                    sum(run[method][key] for run in o["runs"].values()) / len(o["runs"])
                    for o in outputs
                ]
            )
            for key in RESULT_KEYS
        }
        for method in methods
    }


def main(args: argparse.Namespace):
    os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")
    os.makedirs(os.path.join(args.out_dir, "items"), exist_ok=True)
    check_settings(args)
    data = random.Random(args.seed).sample(get_data_default(cleaned=True), k=args.items)
    with multiprocessing.Pool(
        args.workers, initializer=torch.set_num_threads, initargs=(1,)
    ) as pool:
        outputs = list(
            tqdm.tqdm(
                pool.imap(
                    functools.partial(run_and_save, methods=args.methods, args=args),
                    enumerate(data),
                ),
                total=len(data),
            )
        )
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(
            {
                "config": vars(args),
                "refs": [o["ref"] for o in outputs],
                "methods": summarize(outputs, args.methods),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=int, default=200)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument(
        "--length-factors", nargs="+", type=float, default=[0.8, 1.0, 1.2]
    )
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="computed/toy_outputs/12a")
    main(parser.parse_args())
