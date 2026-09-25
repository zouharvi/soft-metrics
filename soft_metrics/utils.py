import statistics
from typing import NamedTuple

import torch


class Item(NamedTuple):
    ref: str
    hyps: list[str]
     

def get_data_raw() -> list[Item]:
    import contextlib
    import glob
    import json
    import os
    import zipfile

    import requests

    # TODO: change to some more standard texts
    with contextlib.chdir(os.path.dirname(__file__)+"/.."):
        os.makedirs("data", exist_ok=True)
        if not os.path.exists("data/wmt26-pearmut.json"):
            print("Downloading WMT26 pearmut campaign sources...")
            url = "https://github.com/wmt-conference/wmt26-general-mt/releases/download/humeval/campaign_sources.zip"
            r = requests.get(url)
            with open("data/campaign_sources.zip", "wb") as f:
                f.write(r.content)
            with zipfile.ZipFile("data/campaign_sources.zip", "r") as zip_ref:
                zip_ref.extractall("data")
            data = []
            for fname in  glob.glob("data/*.json"):
                with open(fname, "r") as f:
                    data.extend(json.load(f)["data"])
                # remove file
                os.remove(fname)
            os.remove("data/campaign_sources.zip")
                
            data_items = []
            for item in [item for doc in data for item in doc]:
                hyps = item["tgt"]
                if "Human (from scratch)" in hyps:
                    ref = hyps.pop("Human (from scratch)")
                elif "Human (postediting)" in hyps:
                    ref = hyps.pop("Human (postediting)")
                else:
                    continue
                hyps = list({x.strip() for x in hyps.values() if x.strip()})
                data_items.append(Item(ref=ref, hyps=hyps))

            with open("data/wmt26-pearmut.json", "w") as f:
                json.dump([item._asdict() for item in data_items], f, indent=2, ensure_ascii=False)

        with open("data/wmt26-pearmut.json", "r") as f:
            data_items = [Item(**item) for item in json.load(f)]
    return data_items


def evaluate_ordering(basic_chrf: list[list[float]], diff_chrf: list[list[float]]) -> float:
    """
    Compute average correlation.
    """

    import scipy.stats

    assert len(basic_chrf) == len(diff_chrf), "Different number of items"

    corrs = []
    for basic_line, diff_line in zip(basic_chrf, diff_chrf):
        assert len(basic_line) == len(diff_line), "Different number of targets in an item"
        # TODO: handles constant lines
        basic_constant = len(set(basic_line)) == 1
        diff_constant = len(set(diff_line)) == 1
        if basic_constant and diff_constant:
            corr = 1.0
        elif basic_constant or diff_constant:
            corr = 0.0
        else:
            corr, _ = scipy.stats.spearmanr(basic_line, diff_line)

        corrs.append(corr)

    return statistics.mean(corrs)


def str_to_tensor(
    x: str | list[str]
) -> torch.Tensor:
    """
    Convert a string to a one-hot tensor based on the observed Sigma/Vocab.
    """

    vocab = set(x)
    tensor = torch.zeros((len(x), len(vocab)))
    vocab_to_i = {c: i for i, c in enumerate(vocab)}
    for i, c in enumerate(x):
        tensor[i, vocab_to_i[c]] = 1.0
    return tensor


def sample_str_distribution(
    x: torch.Tensor, # (len, Sigma/Vocab)
) -> str:
    return "".join([
        # this will create random Unicode characters for large vocab size
        # but as long as they're unique, it's fine
        chr(ord("a") + i)
        for i in  torch.multinomial(x, num_samples=1).squeeze(-1)
    ])


def tokenize(x: str) -> list[str]:
    """
    Tokenize a string into a list of tokens.
    """
    return x.split()