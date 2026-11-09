import argparse
import json
import os
import statistics
import sys

import toml

from soft_metrics.compute import hard_bleu, hard_chrf, hard_rouge

RUNS_12B = "computed/toy_outputs/12b"
REFERENCE_12B = "ce_finetune"
METHODS_12B = [
    "soft_chrf_ce",
    "soft_bleu_ce",
    "soft_rouge_ce",
    "zhukov_ce",
    "casas_ce",
    "wang_ce",
    "reinforce_chrf_ce",
    "reinforce_bleu_ce",
    "reinforce_rouge_ce",
]
SIZES_12B = {"n10000": "10k", "n20000": "20k", "n0": "full"}
SEEDS_12B = [0, 1, 2]
METRICS_12B = {"chrf": hard_chrf, "bleu": hard_bleu, "rouge": hard_rouge}


def run_scores(run: str) -> dict[str, float]:
    with open(os.path.join(run, "outputs.jsonl")) as f:
        pairs = [json.loads(line) for line in f]
    return {
        name: statistics.mean(metric(p["mt"], p["ref"]) * 100 for p in pairs)
        for name, metric in METRICS_12B.items()
    }


def any_missing(paths: list[str]) -> bool:
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        print("Missing:\n" + "\n".join(missing), file=sys.stderr)
    return bool(missing)


def table_12a(args: argparse.Namespace) -> dict | None:
    if any_missing([args.results_12a]):
        return None
    with open(args.results_12a) as f:
        methods = json.load(f)["methods"]
    return {
        method: {k: v[0] for k, v in row.items()}
        | {f"{k}_ci": v[1] for k, v in row.items()}
        for method, row in methods.items()
    }


def table_12b() -> dict | None:
    expected = [
        os.path.join(RUNS_12B, method, size, f"seed{seed}")
        for method in [REFERENCE_12B, *METHODS_12B]
        for size in SIZES_12B
        for seed in SEEDS_12B
    ]
    if any_missing([f"{r}/results.json" for r in expected]):
        return None
    scores = {run: run_scores(run) for run in expected}

    def per_seed(method: str, size: str) -> list[dict[str, float]]:
        return [
            scores[os.path.join(RUNS_12B, method, size, f"seed{seed}")]
            for seed in SEEDS_12B
        ]

    table = {
        REFERENCE_12B: {
            SIZES_12B[size]: {
                metric: statistics.mean(
                    run[metric] for run in per_seed(REFERENCE_12B, size)
                )
                for metric in METRICS_12B
            }
            for size in SIZES_12B
        }
    }
    for method in METHODS_12B:
        table[method] = {}
        for size, label in SIZES_12B.items():
            table[method][label] = {}
            for metric in METRICS_12B:
                gains = [
                    run[metric] - base[metric]
                    for run, base in zip(
                        per_seed(method, size), per_seed(REFERENCE_12B, size)
                    )
                ]
                table[method][label] |= {
                    f"{metric}_gain": statistics.mean(gains),
                    f"{metric}_low": min(gains),
                    f"{metric}_high": max(gains),
                }
    return table


def table_12c(args: argparse.Namespace) -> dict | None:
    if any_missing([args.results_12c]):
        return None
    with open(args.results_12c) as f:
        summary = json.load(f)
    return {
        side: {m: {"mrr": v[0], "ci": v[1]} for m, v in summary[side].items()}
        for side in ["source", "output"]
    } | {"primary": summary["primary"], "unaligned": summary["unaligned"]}


def main(args: argparse.Namespace):
    os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")
    builders = {
        "12a": lambda: table_12a(args),
        "12b": table_12b,
        "12c": lambda: table_12c(args),
    }
    for name in args.tables:
        table = builders[name]()
        if table is not None:
            with open(f"computed/data_{name}.toml", "w") as f:
                toml.dump(table, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tables",
        nargs="+",
        choices=["12a", "12b", "12c"],
        default=["12a", "12b", "12c"],
    )
    parser.add_argument(
        "--results-12a", default="computed/toy_outputs/12a/results.json"
    )
    parser.add_argument(
        "--results-12c", default="computed/toy_outputs/12c/summary.json"
    )
    main(parser.parse_args())
