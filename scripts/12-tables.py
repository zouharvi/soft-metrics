import argparse
import glob
import importlib.util
import json
import os
import statistics
import sys

import toml

RUNS_12B = "computed/toy_outputs/12b"
REFERENCE_12B = "ce_finetune"
SIZES_12B = {"n10000": "10k", "n20000": "20k", "n0": "full"}
SEEDS_12B = [0, 1, 2]
RUNS_TIMING_12B = "computed/toy_outputs/12b_timing"
SCRIPT_12A = "scripts/12a-toy_example_distribution.py"
METRICS = {"chrf": "ChrF", "bleu": "BLEU", "rouge": "ROUGE"}
APPROXES = ["upper", "center", "lower"]
BASELINES = {
    "zhukov": "Zhukov et al., 2018",
    "casas": "Casas et al., 2018",
    "wang": "Wang et al., 2019",
}
COLUMNS_12C = {"12c_source": "source", "12c_output": "output", "12c_match": "output"}


def soft_row(metric: str, approx: str) -> tuple[str, str, dict]:
    return (
        metric,
        f"Soft {METRICS[metric]} ({approx})",
        {
            "12a": f"soft_{metric}_{approx}",
            "12b": f"soft_{metric}_ce" + ("" if approx == "center" else f"_{approx}"),
            "12c_source": f"soft_log_{metric}_{approx}",
            "12c_output": f"soft_{metric}_{approx}",
            "12c_match": f"match_{metric}_{approx}",
        },
    )


def baseline_row(key: str) -> tuple[str, str, dict]:
    return (
        "bleu",
        f"BLEU ({BASELINES[key]})",
        {"12a": key, "12b": f"{key}_ce", "12c_source": key, "12c_output": key},
    )


def reinforce_row(metric: str, samples: int) -> tuple[str, str, dict]:
    return (
        metric,
        f"REINFORCE {METRICS[metric]} ×{samples}",
        {
            "12a": f"reinforce_{metric}_{samples}",
            "12b": f"reinforce_{metric}_ce_{samples}",
            "12c_source": f"reinforce_{metric}_{samples}",
            "12c_output": f"reinforce_{metric}_{samples}",
        },
    )


ROWS = [
    *[
        row
        for metric in METRICS
        for row in [
            *[soft_row(metric, approx) for approx in APPROXES],
            *[baseline_row(key) for key in BASELINES if metric == "bleu"],
            *[reinforce_row(metric, samples) for samples in [100, 1000]],
        ]
    ],
    ("other", "Attention", {"12c_source": "attention"}),
    ("other", "Occlusion", {"12c_output": "occlusion"}),
    ("other", "Random", {"12c_source": "random", "12c_output": "random"}),
]
METHODS_12B = [keys["12b"] for _, _, keys in ROWS if keys.get("12b")]


def run_results(run: str) -> dict:
    with open(os.path.join(run, "results.json")) as f:
        return json.load(f)


def run_scores(run: str) -> dict[str, float]:
    test = run_results(run)["test"]
    return {metric: test[metric] for metric in METRICS}


def step_time(method: str) -> dict:
    run = os.path.join(RUNS_TIMING_12B, method)
    if any_missing([f"{run}/results.json"]):
        return {}
    mean, ci = run_results(run)["times"]["step"]
    return {"step": mean, "step_ci": ci}


def any_missing(paths: list[str]) -> bool:
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        print("Missing:\n" + "\n".join(missing), file=sys.stderr)
    return bool(missing)


def items_12a(args: argparse.Namespace) -> list[str]:
    return sorted(
        glob.glob(os.path.join(os.path.dirname(args.results_12a), "items", "*.json"))
    )


def summarize_items(items: list[str]) -> dict:
    spec = importlib.util.spec_from_file_location("toy_12a", SCRIPT_12A)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    outputs = []
    for path in items:
        with open(path) as f:
            outputs.append(json.load(f))
    return script.summarize(outputs, script.METHODS)


def table_12a(args: argparse.Namespace) -> dict | None:
    items = items_12a(args)
    if os.path.exists(args.results_12a):
        with open(args.results_12a) as f:
            methods = json.load(f)["methods"]
    elif items:
        print(f"12a is partial: {len(items)} items", file=sys.stderr)
        methods = summarize_items(items)
    else:
        any_missing([args.results_12a])
        return None
    return {
        method: {k: v[0] for k, v in row.items()}
        | {f"{k}_ci": v[1] for k, v in row.items()}
        for method, row in methods.items()
    }


def runs_12b(method: str) -> list[str]:
    return [
        os.path.join(RUNS_12B, method, size, f"seed{seed}")
        for size in SIZES_12B
        for seed in SEEDS_12B
    ]


def table_12b() -> dict | None:
    if any_missing([f"{r}/results.json" for r in runs_12b(REFERENCE_12B)]):
        return None
    methods = [
        method
        for method in METHODS_12B
        if not any_missing([f"{r}/results.json" for r in runs_12b(method)])
    ]
    scores = {
        run: run_scores(run)
        for method in [REFERENCE_12B, *methods]
        for run in runs_12b(method)
    }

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
                for metric in METRICS
            }
            for size in SIZES_12B
        }
    }
    for method in methods:
        table[method] = {}
        for size, label in SIZES_12B.items():
            table[method][label] = {}
            for metric in METRICS:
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
                    f"{metric}_std": statistics.stdev(gains),
                }
        table[method]["time"] = step_time(method)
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


def flatten(prefix: str, values: dict) -> dict:
    return {f"{prefix}_{k}": v for k, v in values.items()}


def row_cells(keys: dict, tables: dict) -> dict:
    cells = {}
    if "12a" in tables and keys.get("12a"):
        cells |= flatten("12a", tables["12a"][keys["12a"]])
    if "12b" in tables and keys.get("12b") in tables["12b"]:
        for label, values in tables["12b"][keys["12b"]].items():
            cells |= flatten(f"12b_{label}", values)
    if "12c" in tables:
        for column, side in COLUMNS_12C.items():
            if keys.get(column):
                cells |= flatten(column, tables["12c"][side][keys[column]])
    return cells


def main(args: argparse.Namespace):
    os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")
    builders = {
        "12a": lambda: table_12a(args),
        "12b": table_12b,
        "12c": lambda: table_12c(args),
    }
    tables = {
        name: table for name in args.tables if (table := builders[name]()) is not None
    }
    if not tables:
        return
    output = {
        "tasks": list(tables),
        "rows": [
            {"name": name, "group": group, "applies": [k for k, v in keys.items() if v]}
            | cells
            for group, name, keys in ROWS
            if (cells := row_cells(keys, tables))
        ],
    }
    if "12a" in tables:
        output["12a"] = {"items": len(items_12a(args))}
    if "12b" in tables:
        output["12b"] = {"reference": tables["12b"][REFERENCE_12B]}
    if "12c" in tables:
        output["12c"] = {k: tables["12c"][k] for k in ["primary", "unaligned"]}
    with open("computed/data_12.toml", "w") as f:
        toml.dump(output, f)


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
