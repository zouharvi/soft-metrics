import html
import re
import statistics
import time
from collections.abc import Sequence
from typing import NamedTuple

import torch

BLOCK_TAG = r"</?(?:br|hr|p|div|li|ul|ol|tr|td|th|table|blockquote|h[1-6])\b[^<>]*>"
INLINE_TAG = r"</?[a-zA-Z][^<>]*>"


class Item(NamedTuple):
    ref: str
    hyps: list[str]
    src: str = ""
    langs: str = ""
    systems: dict[str, str] | None = None


def clock() -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def clean(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(BLOCK_TAG, " ", text, flags=re.IGNORECASE)
    text = re.sub(INLINE_TAG, "", text)
    return " ".join(text.split())


def clean_item(item: Item) -> Item:
    return item._replace(
        ref=clean(item.ref),
        hyps=sorted({clean(x) for x in item.hyps} - {""}),
        src=clean(item.src),
        systems={k: c for k, v in (item.systems or {}).items() if (c := clean(v))},
    )


def get_data_raw(cleaned: bool = False) -> list[Item]:
    import contextlib
    import glob
    import json
    import os
    import shutil
    import zipfile

    import requests

    # TODO: change to some more standard texts
    with contextlib.chdir(os.path.dirname(__file__) + "/.."):
        os.makedirs("data", exist_ok=True)
        if not os.path.exists("data/wmt26-pearmut.json"):
            print("Downloading WMT26 pearmut campaign sources...")
            url = "https://github.com/wmt-conference/wmt26-general-mt/releases/download/humeval/campaign_sources.zip"
            r = requests.get(url)
            with open("data/campaign_sources.zip", "wb") as f:
                f.write(r.content)
            with zipfile.ZipFile("data/campaign_sources.zip", "r") as zip_ref:
                zip_ref.extractall("data/campaign_sources")
            data = []
            for fname in sorted(glob.glob("data/campaign_sources/*.json")):
                langs = os.path.basename(fname).removesuffix(".json")
                with open(fname, "r") as f:
                    data.extend((langs, doc) for doc in json.load(f)["data"])
            shutil.rmtree("data/campaign_sources")
            os.remove("data/campaign_sources.zip")

            data_items = []
            for langs, item in [(langs, item) for langs, doc in data for item in doc]:
                hyps = item["tgt"]
                if "Human (from scratch)" in hyps:
                    ref = hyps.pop("Human (from scratch)")
                elif "Human (postediting)" in hyps:
                    ref = hyps.pop("Human (postediting)")
                else:
                    continue
                data_items.append(
                    Item(
                        ref=ref,
                        hyps=sorted({x.strip() for x in hyps.values() if x.strip()}),
                        src=item.get("src_text") or "",
                        langs=langs,
                        systems={
                            k: v.strip() for k, v in hyps.items() if (v or "").strip()
                        },
                    )
                )

            with open("data/wmt26-pearmut.json", "w") as f:
                json.dump(
                    [item._asdict() for item in data_items],
                    f,
                    indent=2,
                    ensure_ascii=False,
                )

        with open("data/wmt26-pearmut.json", "r") as f:
            data_items = [
                Item(**{k: v for k, v in item.items() if k in Item._fields})
                for item in json.load(f)
            ]
    return [clean_item(x) for x in data_items] if cleaned else data_items



def get_data_default(cleaned: bool = False, min_length:int = 10, max_length:int=50) -> list[Item]:
    data = get_data_raw(cleaned)
    # reference length at least 10 words for stability
    data = [
        x
        for x in data
        if len(x.ref.split()) >= min_length and len(x.ref.split()) < max_length and len(x.hyps) >= min_length
    ]
    return data


def evaluate_ordering(
    basic_chrf: list[list[float]], diff_chrf: list[list[float]]
) -> float:
    """
    Compute average correlation.
    """

    import scipy.stats

    assert len(basic_chrf) == len(diff_chrf), "Different number of items"

    corrs = []
    for basic_line, diff_line in zip(basic_chrf, diff_chrf):
        assert len(basic_line) == len(diff_line), (
            "Different number of targets in an item"
        )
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


def mean_and_ci(values):
    import scipy.stats

    n = len(values)
    if n > 1:
        se = scipy.stats.sem(values)
        t_crit = scipy.stats.t.ppf(0.975, n - 1)
        return float(statistics.mean(values)), float(se * t_crit)
    elif n == 1:
        return float(values[0]), 0.0
    return 0.0, 0.0


def str_to_tensor(
    x: str | list[str], vocab: Sequence[str] | None = None
) -> torch.Tensor:
    """
    Convert a string to a one-hot tensor based on the observed Sigma/Vocab.
    """

    vocab_to_i = {c: i for i, c in enumerate(sorted(set(x)) if vocab is None else vocab)}
    tensor = torch.zeros((len(x), len(vocab_to_i)))
    for i, c in enumerate(x):
        tensor[i, vocab_to_i[c]] = 1.0
    return tensor


def sample_str_distribution(
    x: torch.Tensor,  # (len, Sigma/Vocab)
) -> str:
    return "".join(
        [
            # this will create random Unicode characters for large vocab size
            # but as long as they're unique, it's fine
            chr(ord("a") + i)
            for i in torch.multinomial(x, num_samples=1).squeeze(-1)
        ]
    )


def tokenize(x: str) -> list[str]:
    """
    Tokenize a string into a list of tokens.
    """
    return x.split()

def seq_to_tensor(seq:list[str], vocab: dict) -> torch.Tensor:
    vocab_size = len(vocab)
    
    t = torch.zeros(len(seq), vocab_size)
    for i, tok in enumerate(seq):
        t[i, vocab[tok]] = 1.0
    return t

def plot_probability_sequences(
    probabilities: list[torch.Tensor],
    labels: list[Sequence[str]] | None = None,
    titles: list[str] | None = None,
    show: bool = True,
):
    """Plot token and corresponding character probabilities as heatmaps.

    Rows represent sequence positions and columns represent vocabulary entries.
    The function returns ``(figure, axes)`` so callers can further customize or
    save the plot. Matplotlib is imported lazily to keep plotting optional.
    """
    if not all(probs.ndim == 2 for probs in probabilities):
        raise ValueError("all probability tensors must be two-dimensional")
    if labels is not None:
        for probs, lab in zip(probabilities, labels):
            if len(lab) != probs.shape[1]:
                raise ValueError(
                    "labels must match the probablity dist vocabulary size"
                )

    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(
        1,
        len(probabilities),
        figsize=(9 * len(probabilities), 6),
        constrained_layout=True,
    )
    plots = []
    for i in range(len(probabilities)):
        lab = labels[i] if labels is not None else None
        tit = titles[i] if titles is not None else None
        ax = axes[i] if len(probabilities) > 1 else axes
        plots.append((ax, probabilities[i], lab, tit))
    for axis, values, ax_labels, title in plots:
        image = axis.imshow(
            values.detach().cpu().numpy(),
            aspect="auto",
            interpolation="nearest",
            vmin=0.0,
            vmax=1.0,
            cmap="viridis",
        )
        axis.set_title(title)
        axis.set_xlabel("Vocabulary")
        axis.set_ylabel("Sequence position")
        axis.set_yticks(range(values.shape[0]))
        if ax_labels is not None:
            axis.set_xticks(range(len(ax_labels)), ax_labels, rotation=45, ha="right")
        figure.colorbar(image, ax=axis, label="Probability")

    if show:
        plt.show()
    return figure, axes
