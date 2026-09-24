# %%
import torch

from soft_metrics.compute import hard_chrf, hard_chrf_expected, soft_chrf

print(soft_chrf(
    # abb
    hyp=torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]),
    # aab
    ref=torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
).item())

print(hard_chrf("abb", "aab", clipped=False))


# %%

hyp = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.3, 0.7], [0.0, 1.0]])
ref = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
print(hard_chrf_expected(hyp, ref, samples=1000))
print(soft_chrf(hyp, ref).item())


# %%

from soft_metrics.utils import get_data_raw, str_to_onehot_tensor

data = get_data_raw()

soft_chrf_vals = []
soft_chrf_clipped_vals = []
hard_chrf_vals = []
hard_chrf_clipped_vals = []
for item in data[:10]:
    for hyp in item.hyps:
        # need "joint" Sigma, so one-hot together
        hypref = str_to_onehot_tensor(hyp+item.ref)
        hyp_tensor = hypref[:len(hyp)]
        ref_tensor = hypref[len(hyp):]
        soft_chrf_vals.append(soft_chrf(hyp_tensor, ref_tensor, clipped=False).item())
        soft_chrf_clipped_vals.append(soft_chrf(hyp_tensor, ref_tensor, clipped=True).item())
        hard_chrf_vals.append(hard_chrf(hyp, item.ref, clipped=False))
        hard_chrf_clipped_vals.append(hard_chrf(hyp, item.ref, clipped=True))    

import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "serif"

plt.scatter(
    hard_chrf_clipped_vals,
    soft_chrf_clipped_vals,
    color="#b2b",
    s=10,
    marker=".",
)
# plot linear line from 0 to 1
# plt.plot([0, 1], [0, 1], color="black", linestyle="-", linewidth=1)
plt.gca().spines[["top", "right"]].set_visible(False)
plt.xlabel("hard chrF (clipped)")
plt.ylabel("soft chrF (clipped)")
plt.show()

# %%

from soft_metrics.compute import hard_chrf, hard_chrf_expected, soft_chrf
from soft_metrics.utils import get_data_raw, str_to_onehot_tensor

hyp = "a" * 1000 + "b" * 6
ref = "a" * 6 + "b" * 1000
hypref = str_to_onehot_tensor(hyp+ref)
hyp_tensor = hypref[:len(hyp)]
ref_tensor = hypref[len(hyp):]
print(soft_chrf(hyp_tensor, ref_tensor, clipped=True).item())
print(hard_chrf(hyp, ref, clipped=True))
print(hard_chrf_expected(hyp_tensor, ref_tensor, samples=100, clipped=True))

# %%

# Worst case scenario for soft distributions (Mean Field Approximation Gap)
# Here we show that when the model is highly uncertain (high entropy),
# the soft ChrF (Mean Field Approximation) completely diverges from the true expectation.

# We use a vocabulary of 26 letters and sequence length of 50.
# Both hyp and ref are perfectly flat/uniform distributions.
V = 26
L = 50
hyp_uniform = torch.ones(L, V) / V
ref_uniform = torch.ones(L, V) / V

print("\n--- Mean Field vs True Expectation (Uniform Distribution) ---")
# Soft ChrF sees that the expected counts perfectly align (c_h == c_r), so it returns 1.0!
print("Soft ChrF:", soft_chrf(hyp_uniform, ref_uniform, clipped=True).item())

# The true expectation samples random strings. Because the space is large (26^50),
# the chance of random strings matching is tiny, so the true expected ChrF is very close to 0!
print("Hard ChrF:", hard_chrf_expected(hyp_uniform, ref_uniform, samples=100))

# %%

# Worst case scenario for a DETERMINISTIC reference
# The reference is a single character 'a'.
# The hypothesis has length 100, and at every position, assigns probability 1/100 to 'a'.
# This maximizes the Poisson-Binomial gap bounded by 1/e.

V_det = 1000
L_det = 100

ref_det = torch.zeros(1, V_det)
ref_det[0, 0] = 1.0 # Deterministic 'a'

hyp_det = torch.zeros(L_det, V_det)
hyp_det[:, 0] = 1.0 / L_det # P('a') = 1/L at all positions
# Distribute the rest of the probability uniformly to make self-matches of other characters approach 0
hyp_det[:, 1:] = (1.0 - 1.0 / L_det) / (V_det - 1)

print("Soft ChrF:", soft_chrf(hyp_det, ref_det, clipped=True, N=1).item())
print("Hard ChrF:", hard_chrf_expected(hyp_det, ref_det, samples=1000, clipped=True))

# %%

# finding worst case for probabilistic r and h
import matplotlib.pyplot as plt

vocab_sizes = [2, 50, 100, 200, 500]

# for h_len in range(2, 10):
for h_len in [10, 50, 100, 200]:
    worst_diff = []

    for vocab_size in vocab_sizes:
        soft_chrf_vals_local = []
        hard_chrf_vals_local = []
        for _ in range(20):
            ref = torch.rand(h_len, vocab_size)
            ref = ref / ref.sum(dim=1, keepdim=True)
            hyp = torch.rand(h_len, vocab_size)
            hyp = hyp / hyp.sum(dim=1, keepdim=True)
            soft_chrf_vals_local.append(soft_chrf(hyp, ref, clipped=True).item())
            hard_chrf_vals_local.append(hard_chrf_expected(hyp, ref, samples=1000, clipped=True))
        worst_diff.append(max([
            abs(a - b) for a, b in zip(soft_chrf_vals_local, hard_chrf_vals_local)
        ]))
    out = plt.plot(
        vocab_sizes,
        worst_diff,
        label=f"|h|=|r|={h_len}",
    )
    # get color from out
    color = out[0].get_color()

    bounds = [
        (1 / 6) * sum([
            min(1.0, (vocab_size ** n / (2 * (h_len - n + 1))) ** 0.5)
            for n in range(1, 6 + 1)
        ])
        for vocab_size in vocab_sizes
    ]
    plt.plot(
        vocab_sizes,
        bounds,
        color=color,
        linestyle="--",
    )

plt.gca().spines[["top", "right"]].set_visible(False)

plt.ylabel("Error")
plt.xlabel("Vocab Size")
plt.legend()
plt.show()