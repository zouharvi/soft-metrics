import torch
import matplotlib.pyplot as plt
import numpy as np

from soft_chrf.utils import str_to_onehot_tensor, get_data_raw
from soft_chrf.compute import soft_chrf, hard_chrf, hard_chrf_expected
plt.rcParams["font.family"] = "serif"


fig, axs = plt.subplots(1, 3, figsize=(11, 3))
DATA_SIZE = 100
data = get_data_raw()


soft_chrf_vals = []
hard_chrf_vals = []
for item in data[:DATA_SIZE]:
    for hyp in item.hyps[:1]:
        # need "joint" Sigma, so one-hot together
        hypref = str_to_onehot_tensor(hyp+item.ref)
        hyp_tensor = hypref[:len(hyp)]
        ref_tensor = hypref[len(hyp):]
        soft_chrf_vals.append(soft_chrf(hyp_tensor, ref_tensor, clipped=True).item())
        hard_chrf_vals.append(hard_chrf(hyp, item.ref, clipped=True))    

axs[0].scatter(
    hard_chrf_vals,
    soft_chrf_vals,
    color="black",
    s=10,
    marker=".",
)
axs[0].set_title("Deterministic+Deterministic")

soft_chrf_vals = []
hard_chrf_vals = []
for item in data[:DATA_SIZE]:
    # do only the first hypothesis
    for hyp in item.hyps[:1]:
        # need "joint" Sigma, so one-hot together
        hypref = str_to_onehot_tensor(hyp+item.ref)
        hyp_tensor = hypref[:len(hyp)]
        # make hyp_tensor probabilistic by adding noise but still normalize
        hyp_tensor = hyp_tensor + torch.rand_like(hyp_tensor) / 1
        hyp_tensor = hyp_tensor / hyp_tensor.sum(dim=1, keepdim=True)

        ref_tensor = hypref[len(hyp):]
        soft_chrf_vals.append(soft_chrf(hyp_tensor, ref_tensor, clipped=True).item())
        hard_chrf_vals.append(hard_chrf_expected(hyp_tensor, ref_tensor, clipped=True))   

axs[1].scatter(
    hard_chrf_vals,
    soft_chrf_vals,
    color="black",
    s=10,
    marker=".",
)
axs[1].set_title("Probabilistic+Deterministic")
axs[1].fill_between(
    x=[0, 1],
    y1=[0, 1],
    y2=[1/np.e, 1+1/np.e],
    color="#f2b",
    alpha=0.1,
    linewidth=0,
    zorder=-20,
)
axs[1].text(
    x=0.65,
    y=0.95,
    s="1/e bound",
    color="#f2b",
    fontsize=9,
)

soft_chrf_vals = []
hard_chrf_vals = []
for item in data[:DATA_SIZE]:
    for hyp in item.hyps[:1]:
        # need "joint" Sigma, so one-hot together
        hypref = str_to_onehot_tensor(hyp+item.ref)
        hyp_tensor = hypref[:len(hyp)]
        # make hyp_tensor probabilistic by adding noise but still normalize
        hyp_tensor = hyp_tensor + torch.rand_like(hyp_tensor) / 1
        hyp_tensor = hyp_tensor / hyp_tensor.sum(dim=1, keepdim=True)

        ref_tensor = hypref[len(hyp):]
        # make ref_tensor probabilistic by adding noise but still normalize
        ref_tensor = ref_tensor + torch.rand_like(ref_tensor) / 1
        ref_tensor = ref_tensor / ref_tensor.sum(dim=1, keepdim=True)
        soft_chrf_vals.append(soft_chrf(hyp_tensor, ref_tensor, clipped=True).item())
        hard_chrf_vals.append(hard_chrf_expected(hyp_tensor, ref_tensor, clipped=True))   

axs[2].scatter(
    hard_chrf_vals,
    soft_chrf_vals,
    color="black",
    s=10,
    marker=".",
)
axs[2].set_title("Probabilistic+Probabilistic")
axs[2].fill_between(
    x=[0, 1],
    y1=[0, 1],
    y2=[1/np.e, 1+1/np.e],
    color="#f2b",
    alpha=0.1,
    linewidth=0,
    zorder=-20,
)
axs[2].text(
    x=0.65,
    y=0.95,
    s="1/e bound",
    color="#f2b",
    fontsize=9,
)


# TODO: add correlations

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
plt.show()