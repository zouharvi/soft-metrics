# %%
from soft_chrf.compute import soft_chrf, hard_chrf, hard_chrf_dist_expected
import torch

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
print(hard_chrf_dist_expected(hyp, ref, samples=1000))
print(soft_chrf(hyp, ref).item())


# %%

from soft_chrf.utils import str_to_onehot_tensor, get_data_raw

data = get_data_raw()

soft_chrf_vals = []
soft_chrf_clipped_vals = []
hard_chrf_vals = []
hard_chrf_clipped_vals = []
for item in data[:10]:
    for tgt in item.tgts:
        # need "joint" Sigma, so one-hot together
        hypref = str_to_onehot_tensor(tgt+item.ref)
        hyp_tensor = hypref[:len(tgt)]
        ref_tensor = hypref[len(tgt):]
        soft_chrf_vals.append(soft_chrf(hyp_tensor, ref_tensor, clipped=False).item())
        soft_chrf_clipped_vals.append(soft_chrf(hyp_tensor, ref_tensor, clipped=True).item())
        hard_chrf_vals.append(hard_chrf(tgt, item.ref, clipped=False))
        hard_chrf_clipped_vals.append(hard_chrf(tgt, item.ref, clipped=True))    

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

# worst case scenario

from soft_chrf.utils import str_to_onehot_tensor, get_data_raw

hyp = "a" * 1000 + "b" * 6
ref = "a" * 6 + "b" * 1000
hypref = str_to_onehot_tensor(hyp+ref)
hyp_tensor = hypref[:len(hyp)]
ref_tensor = hypref[len(hyp):]
print(soft_chrf(hyp_tensor, ref_tensor, clipped=False).item())
print(soft_chrf(hyp_tensor, ref_tensor, clipped=True).item())
print(hard_chrf(hyp, ref, clipped=False))
print(hard_chrf(hyp, ref, clipped=True))