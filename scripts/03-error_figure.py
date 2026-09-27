# %%

import os
import random
import statistics

import matplotlib.pyplot as plt
import scipy.stats
import torch
import tqdm

os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")

from soft_metrics.compute import (
    hard_bleu_expected,
    hard_chrf_expected,
    hard_rouge_expected,
    soft_bleu,
    soft_chrf,
    soft_rouge,
)
from soft_metrics.utils import get_data_raw, str_to_tensor

data = get_data_raw()
# reference length at least 10 words for stability
data = [x for x in data if len(x.ref.split()) >= 10 and len(x.ref.split()) < 50 and len(x.hyps) >= 10]
data = random.Random(0).sample(data, k=10)
random.seed(0)

def compute_metrics(
    data,
    metric_name,
    hyp_type="deterministic",
    ref_type="deterministic",
):
    print(f"Computing metrics for {metric_name} with hyp_type={hyp_type} and ref_type={ref_type}")
    
    soft_vals_upper, soft_vals_mean, soft_vals_lower = [], [], []
    hard_vals = []
    
    corr_item_u, corr_item_m, corr_item_l = [], [], []
    
    for item in tqdm.tqdm(data):
        soft_item_u, soft_item_m, soft_item_l = [], [], []
        hard_item_local = []
        for hyp in random.sample(item.hyps, k=10):
            # need "joint" Sigma, so one-hot together
            hypref = str_to_tensor(hyp+item.ref)
            hyp_tensor = hypref[:len(hyp)]
            ref_tensor = hypref[len(hyp):]

            if hyp_type == "probabilistic":
                hyp_tensor = hyp_tensor + torch.rand_like(hyp_tensor) / 100
                hyp_tensor = hyp_tensor / hyp_tensor.sum(dim=1, keepdim=True)

            if ref_type == "probabilistic":
                ref_tensor = ref_tensor + torch.rand_like(ref_tensor) / 100
                ref_tensor = ref_tensor / ref_tensor.sum(dim=1, keepdim=True)

            hard_samples = 100 if hyp_type == "probabilistic" or ref_type == "probabilistic" else 1

            if metric_name == "chrf":
                sv_u = soft_chrf(hyp_tensor, ref_tensor, clipped=True, approx="upper").item()
                sv_m = soft_chrf(hyp_tensor, ref_tensor, clipped=True, approx="center").item()
                sv_l = soft_chrf(hyp_tensor, ref_tensor, clipped=True, approx="lower").item()
                hard_val = hard_chrf_expected(hyp_tensor, ref_tensor, samples=hard_samples, clipped=True)
            elif metric_name == "bleu":
                sv_u = soft_bleu(hyp_tensor, ref_tensor, clipped=True, approx="upper").item()
                sv_m = soft_bleu(hyp_tensor, ref_tensor, clipped=True, approx="center").item()
                sv_l = soft_bleu(hyp_tensor, ref_tensor, clipped=True, approx="lower").item()
                hard_val = hard_bleu_expected(hyp_tensor, ref_tensor, samples=hard_samples, clipped=True)
            elif metric_name == "rouge":
                sv_u = soft_rouge(hyp_tensor, ref_tensor, clipped=True, approx="upper").item()
                sv_m = soft_rouge(hyp_tensor, ref_tensor, clipped=True, approx="center").item()
                sv_l = soft_rouge(hyp_tensor, ref_tensor, clipped=True, approx="lower").item()
                hard_val = hard_rouge_expected(hyp_tensor, ref_tensor, samples=hard_samples, clipped=True)
            else:
                raise ValueError(f"Unknown metric: {metric_name}")

            soft_item_u.append(sv_u)
            soft_item_m.append(sv_m)
            soft_item_l.append(sv_l)
            hard_item_local.append(hard_val)
            
            soft_vals_upper.append(sv_u)
            soft_vals_mean.append(sv_m)
            soft_vals_lower.append(sv_l)
            hard_vals.append(hard_val)
            
        corr_item_u.append(scipy.stats.kendalltau(soft_item_u, hard_item_local)[0])
        corr_item_m.append(scipy.stats.kendalltau(soft_item_m, hard_item_local)[0])
        corr_item_l.append(scipy.stats.kendalltau(soft_item_l, hard_item_local)[0])

    return {
        "hard": [v * 100 for v in hard_vals],
        "upper": [v * 100 for v in soft_vals_upper],
        "center": [v * 100 for v in soft_vals_mean],
        "lower": [v * 100 for v in soft_vals_lower],
        "corr_global_u": float(scipy.stats.kendalltau(soft_vals_upper, hard_vals)[0]), # type: ignore
        "corr_global_m": float(scipy.stats.kendalltau(soft_vals_mean, hard_vals)[0]), # type: ignore
        "corr_global_l": float(scipy.stats.kendalltau(soft_vals_lower, hard_vals)[0]), # type: ignore
        "corr_item_u": statistics.mean(corr_item_u),
        "corr_item_m": statistics.mean(corr_item_m),
        "corr_item_l": statistics.mean(corr_item_l),
    }

TEXT_KWARGS = dict(
    ha="left",
    fontsize=8,
)
SCATTER_KWARGS = dict(
    s=2,
    marker="o",
    edgecolor=None,
    linewidth=0,
    alpha=0.6,
)

metrics = ["chrf", "bleu", "rouge"]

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
        res = compute_metrics(
            data,
            metric,
            hyp_type=hyp_type,
            ref_type=ref_type,
        )
        ax = axs[metric_i, col]
        
        ax.scatter(res["hard"], res["upper"], color="darkgreen", label="Upper", **SCATTER_KWARGS)
        ax.scatter(res["hard"], res["center"], color="darkblue", label="Mean", **SCATTER_KWARGS)
        ax.scatter(res["hard"], res["lower"], color="darkred", label="Lower", **SCATTER_KWARGS)
        
        ax.text(0.5, 0.21, f"$\\tau_\\text{{global}}$={res['corr_global_u']:.2f}, $\\tau_\\text{{item}}$={res['corr_item_u']:.2f} (upper)", color="darkgreen", transform=ax.transAxes, **TEXT_KWARGS)
        ax.text(0.5, 0.13, f"$\\tau_\\text{{global}}$={res['corr_global_m']:.2f}, $\\tau_\\text{{item}}$={res['corr_item_m']:.2f} (mean)", color="darkblue", transform=ax.transAxes, **TEXT_KWARGS)
        ax.text(0.5, 0.05, f"$\\tau_\\text{{global}}$={res['corr_global_l']:.2f}, $\\tau_\\text{{item}}$={res['corr_item_l']:.2f} (lower)", color="darkred", transform=ax.transAxes, **TEXT_KWARGS)
        
        if metric_i == 0:
            ax.set_title(titles[col])

for metric_i, metric in enumerate(metrics):
    for col in range(3):
        ax = axs[metric_i, col]
        ax.plot([0, 100], [0, 100], color="gray", linestyle="-", linewidth=1, zorder=-10)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_aspect('equal')
        ax.set_xlabel(f"hard-{metric_names[metric]}")
        ax.set_ylabel(f"soft-{metric_names[metric]}")
        ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout(pad=0.2, h_pad=2.0)

if not os.path.exists("computed"):
    os.makedirs("computed")
plt.savefig("computed/absolute_error.svg")
plt.show()
