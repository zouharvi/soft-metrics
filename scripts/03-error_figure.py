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
from soft_metrics.compute import hard_bleu_expected, soft_bleu
from soft_metrics.compute import hard_rouge_expected, soft_rouge
from soft_metrics.utils import get_data_raw, str_to_tensor

plt.rcParams["font.family"] = "serif"
fig, axs = plt.subplots(1, 3, figsize=(11, 3))
data = get_data_raw()

def compute_chrfs(
    data,
    hyp_type="deterministic",
    ref_type="deterministic",
) -> tuple[list[float], list[float], float, float]:
    soft_chrf_global = []
    hard_chrf_global = []
    corr_item = []
    for item in tqdm.tqdm(random.Random(0).sample(data, k=10)):
        soft_chrf_item_local = []
        hard_chrf_item_local = []
        for hyp in item.hyps:
            # need "joint" Sigma, so one-hot together
            hypref = str_to_tensor(hyp+item.ref)
            hyp_tensor = hypref[:len(hyp)]
            ref_tensor = hypref[len(hyp):]

            if hyp_type == "probabilistic":
                # make hyp_tensor probabilistic by adding noise but still normalize
                hyp_tensor = hyp_tensor + torch.rand_like(hyp_tensor) / 100
                hyp_tensor = hyp_tensor / hyp_tensor.sum(dim=1, keepdim=True)

            if ref_type == "probabilistic":
                # make ref_tensor probabilistic by adding noise but still normalize
                ref_tensor = ref_tensor + torch.rand_like(ref_tensor) / 100
                ref_tensor = ref_tensor / ref_tensor.sum(dim=1, keepdim=True)

            soft_chrf_val = soft_chrf(hyp_tensor, ref_tensor, clipped=True).item()
            hard_chrf_val = hard_chrf_expected(
                hyp_tensor, ref_tensor,
                samples=100 if hyp_type == "probabilistic" or ref_type == "probabilistic" else 1,
                clipped=True
            )
            soft_chrf_item_local.append(soft_chrf_val)
            hard_chrf_item_local.append(hard_chrf_val)
            soft_chrf_global.append(soft_chrf_val)
            hard_chrf_global.append(hard_chrf_val)
        corr_item.append(scipy.stats.kendalltau(soft_chrf_item_local, hard_chrf_item_local)[0])

    corr_item = statistics.mean(corr_item)
    corr_global = float(scipy.stats.kendalltau(soft_chrf_global, hard_chrf_global)[0]) # type: ignore

    return (soft_chrf_global, hard_chrf_global, corr_global, corr_item)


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

soft_chrf_vals, hard_chrf_vals, corr_global, corr_item = compute_chrfs(
    data,
    hyp_type="deterministic",
    ref_type="deterministic",
)
axs[0].scatter(hard_chrf_vals, soft_chrf_vals, **SCATTER_KWARGS)
axs[0].text(s=f"Item τ: {corr_item:.2f}\nGlobal τ: {corr_global:.2f}", transform=axs[0].transAxes, **TEXT_KWARGS)
axs[0].set_title("Deterministic+Deterministic")

soft_chrf_vals, hard_chrf_vals, corr_global, corr_item = compute_chrfs(
    data,
    hyp_type="probabilistic",
    ref_type="deterministic",
)
axs[1].scatter( hard_chrf_vals, soft_chrf_vals, **SCATTER_KWARGS)
axs[1].text(s=f"Item τ: {corr_item:.2f}\nGlobal τ: {corr_global:.2f}", transform=axs[1].transAxes, **TEXT_KWARGS)
axs[1].set_title("Probabilistic+Deterministic")

soft_chrf_vals, hard_chrf_vals, corr_global, corr_item = compute_chrfs(
    data,
    hyp_type="probabilistic",
    ref_type="probabilistic",
)
axs[2].scatter(hard_chrf_vals, soft_chrf_vals, **SCATTER_KWARGS)
axs[2].text(s=f"Item τ: {corr_item:.2f}\nGlobal τ: {corr_global:.2f}", transform=axs[2].transAxes, **TEXT_KWARGS)
axs[2].set_title("Probabilistic+Probabilistic")

for ax in axs:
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
    ax.set_xlabel("hard chrF")
    ax.set_ylabel("soft chrF")
    ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout(pad=0.1)

if not os.path.exists("computed"):
    os.makedirs("computed")
plt.savefig("computed/absolute_error_chrf.svg")
plt.show()

# %%