import argparse
import json
import os

import torch
from comet import download_model, load_from_checkpoint


def main(args: argparse.Namespace):
    os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")
    model = load_from_checkpoint(download_model(args.model))
    for run in args.runs:
        with open(os.path.join(run, "outputs.jsonl")) as f:
            samples = [json.loads(line) for line in f]
        output = model.predict(
            samples,
            batch_size=args.batch_size,
            gpus=1 if torch.cuda.is_available() else 0,
            progress_bar=False,
        )
        with open(os.path.join(run, "results.json")) as f:
            results = json.load(f)
        results["test"]["comet"] = float(output["system_score"])
        results["test"]["comet_model"] = args.model
        with open(os.path.join(run, "results.json"), "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(run, results["test"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--model", default="Unbabel/wmt22-comet-da")
    parser.add_argument("--batch-size", type=int, default=64)
    main(parser.parse_args())
