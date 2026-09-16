import torch
from soft_chrf.compute import soft_chrf, hard_chrf, hard_chrf_expected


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