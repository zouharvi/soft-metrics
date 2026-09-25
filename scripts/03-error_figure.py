# %%

import os
import random
import statistics
import tqdm
import matplotlib.pyplot as plt
import scipy.stats
import torch

os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")

from soft_metrics.compute import hard_chrf_expected, soft_chrf
from soft_metrics.compute import hard_bleu_expected, soft_bleu, hard_bleu
from soft_metrics.compute import hard_rouge_expected, soft_rouge
from soft_metrics.utils import get_data_raw, str_to_tensor

data = get_data_raw()
# reference length at least 10 words for stability
data = [x for x in data if len(x.ref.split()) >= 10]
data = random.Random(0).sample(data, k=100)

def compute_metrics(
    data,
    metric_name,
    hyp_type="deterministic",
    ref_type="deterministic",
) -> tuple[list[float], list[float], float, float]:
    print(f"Computing metrics for {metric_name} with hyp_type={hyp_type} and ref_type={ref_type}")
    soft_vals = []
    hard_vals = []
    corr_item = []
    for item in tqdm.tqdm(data):
        soft_item_local = []
        hard_item_local = []
        for hyp in item.hyps:
            # need "joint" Sigma, so one-hot together
            hypref = str_to_tensor(hyp+item.ref)
            hyp_tensor = hypref[:len(hyp)]
            ref_tensor = hypref[len(hyp):]

            soft_val = None
            hard_val = None

            if hyp_type == "probabilistic":
                # make hyp_tensor probabilistic by adding noise but still normalize
                hyp_tensor = hyp_tensor + torch.rand_like(hyp_tensor) / 100
                hyp_tensor = hyp_tensor / hyp_tensor.sum(dim=1, keepdim=True)

            if ref_type == "probabilistic":
                # make ref_tensor probabilistic by adding noise but still normalize
                ref_tensor = ref_tensor + torch.rand_like(ref_tensor) / 100
                ref_tensor = ref_tensor / ref_tensor.sum(dim=1, keepdim=True)

            if metric_name == "chrf":
                soft_val = soft_chrf(hyp_tensor, ref_tensor, clipped=True).item()
                hard_val = hard_chrf_expected(
                    hyp_tensor, ref_tensor,
                    samples=100 if hyp_type == "probabilistic" or ref_type == "probabilistic" else 1,
                    clipped=True
                )
            elif metric_name == "bleu":
                soft_val = soft_bleu(hyp_tensor, ref_tensor, clipped=True).item()
                hard_val = hard_bleu_expected(
                    hyp_tensor, ref_tensor,
                    samples=100 if hyp_type == "probabilistic" or ref_type == "probabilistic" else 1,
                    clipped=True
                )
            elif metric_name == "rouge":
                soft_val = soft_rouge(hyp_tensor, ref_tensor, clipped=True).item()
                hard_val = hard_rouge_expected(
                    hyp_tensor, ref_tensor,
                    samples=100 if hyp_type == "probabilistic" or ref_type == "probabilistic" else 1,
                    clipped=True
                )

            soft_item_local.append(soft_val)
            hard_item_local.append(hard_val)
            soft_vals.append(soft_val)
            hard_vals.append(hard_val)
        corr_item.append(scipy.stats.kendalltau(soft_item_local, hard_item_local)[0])

    corr_item = statistics.mean(corr_item)
    corr_global = float(scipy.stats.kendalltau(soft_vals, hard_vals)[0]) # type: ignore

    return (soft_vals, hard_vals, corr_global, corr_item)



TEXT_KWARGS = dict(
    x=0.95,
    y=0.15,
    ha="right",
)
SCATTER_KWARGS = dict(
    color="black",
    s=2,
    marker="o",
    edgecolor=None,
    linewidth=0,
)

metrics = ["chrf", "bleu", "rouge"]
# metrics = ["bleu"]

metric_names = {
    "chrf": "ChrF",
    "bleu": "BLEU",
    "rouge": "ROUGE",
}
conditions = [
    ("deterministic", "deterministic"),
    ("probabilistic", "deterministic"),
    ("probabilistic", "probabilistic")
]
titles = [
    "Deterministic+Deterministic",
    "Probabilistic+Deterministic",
    "Probabilistic+Probabilistic"
]

plt.rcParams["font.family"] = "serif"
fig, axs = plt.subplots(len(metrics), 3, figsize=(11, 3*len(metrics)))
axs = axs.reshape(len(metrics), 3)

for metric_i, metric in enumerate(metrics):
    for col, (hyp_type, ref_type) in enumerate(conditions):
        soft_vals, hard_vals, corr_global, corr_item = compute_metrics(
            data,
            metric,
            hyp_type=hyp_type,
            ref_type=ref_type,
        )
        ax = axs[metric_i, col]
        ax.scatter(hard_vals, soft_vals, **SCATTER_KWARGS)
        ax.text(s=f"Item τ: {corr_item:.2f}\nGlobal τ: {corr_global:.2f}", transform=ax.transAxes, **TEXT_KWARGS)
        if metric_i == 0:
            ax.set_title(titles[col])

for metric_i, metric in enumerate(metrics):
    for col in range(3):
        ax = axs[metric_i, col]
        # plot linear line from 0 to 1
        ax.plot(
            [0, 1],
            [0, 1],
            color="#f2b",
            linestyle="-",
            linewidth=1,
            zorder=-10
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect('equal')
        ax.set_xlabel(f"hard-{metric_names[metric]}")
        ax.set_ylabel(f"soft-{metric_names[metric]}")
        ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout(pad=0.2)

if not os.path.exists("computed"):
    os.makedirs("computed")
plt.savefig("computed/absolute_error.svg")
plt.show()
