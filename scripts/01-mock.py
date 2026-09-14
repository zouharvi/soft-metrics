# %%

import fastchrf
import torch

def basic_chrf(ref: str, hyp: str) -> float:
    # TODO: rewrite self
    return fastchrf.pairwise_chrf([[ref]], [[hyp]], 6, 2, False)[0][0][0] / 100 # type: ignore

def diff_chrf_tensor(
    preds: torch.Tensor, 
    targets: torch.Tensor, 
    pred_mask: torch.Tensor | None = None, 
    ref_mask: torch.Tensor | None = None, 
    beta: float = 2.0, 
    max_n: int = 6
) -> torch.Tensor:
    """
    Computes a differentiable character n-gram F-score (chrF).
    
    Inputs must be at the character level to compute standard chrF; if passed 
    subword/token logits, this evaluates a token-level n-gram F-score.
    
    Args:
        preds: Softmax probabilities of shape (batch, pred_len, vocab_size).
        targets: Target indices of shape (batch, ref_len).
        pred_mask: Padding mask for predictions (batch, pred_len).
        ref_mask: Padding mask for targets (batch, ref_len).
        beta: Weight of recall relative to precision (default 2.0 for chrF2).
        max_n: Maximum n-gram order.
        
    Returns:
        chrF scores of shape (batch,).
    """
    B, Lp, V = preds.shape
    _, Lr = targets.shape

    if pred_mask is None:
        pred_mask = torch.ones((B, Lp), device=preds.device, dtype=preds.dtype)
    if ref_mask is None:
        ref_mask = torch.ones((B, Lr), device=targets.device, dtype=preds.dtype)

    # S[b, i, j] is the probability of generating targets[b, j] at pred position i.
    targets_expanded = targets.unsqueeze(1).expand(-1, Lp, -1)
    S = preds.gather(2, targets_expanded) * pred_mask.unsqueeze(2) * ref_mask.unsqueeze(1)

    avg_precision = torch.zeros(B, device=preds.device)
    avg_recall = torch.zeros(B, device=preds.device)
    valid_n = 0

    # M tracks the sequential products of aligned matches
    M = S 
    
    for n in range(1, max_n + 1):
        if Lr < n or Lp < n:
            break

        # Compute probability of the full n-gram match via diagonal sequence products
        if n > 1:
            M = M[:, :-1, :-1] * S[:, n-1:, n-1:]

        # Sequence bounds valid for current n-gram order
        ref_mask_n = ref_mask.unfold(1, n, 1).prod(dim=-1)
        pred_mask_n = pred_mask.unfold(1, n, 1).prod(dim=-1)

        # Compute duplicate occurrences in the reference to cap expected match scores
        targets_unfold = targets.unfold(1, n, 1)
        K = (targets_unfold.unsqueeze(2) == targets_unfold.unsqueeze(1)).all(dim=-1)
        K = K * ref_mask_n.unsqueeze(1) * ref_mask_n.unsqueeze(2)
        C = K.sum(dim=-1) 

        # Multiplicity inverse (avoids dividing by zero for padded positions)
        C_inv = torch.where(C > 0, 1.0 / C, torch.zeros_like(C, dtype=preds.dtype))

        # Expected counts of each reference n-gram occurring in the prediction
        E = M.sum(dim=1)

        # Apply clipping (min) to bound expectation against true reference multiplicity
        match_n = (torch.min(C.type_as(E), E) * C_inv).sum(dim=-1)

        P_n = pred_mask_n.sum(dim=-1)
        R_n = ref_mask_n.sum(dim=-1)

        avg_precision += match_n / (P_n + 1e-8)
        avg_recall += match_n / (R_n + 1e-8)
        valid_n += 1

    if valid_n == 0:
        return torch.zeros(B, device=preds.device)

    avg_precision = avg_precision / valid_n
    avg_recall = avg_recall / valid_n

    beta_sq = beta ** 2
    score = (1 + beta_sq) * (avg_precision * avg_recall) / (beta_sq * avg_precision + avg_recall + 1e-8)
    return score

def diff_chrf_unicode(ref: str, hyp: str) -> float:
    try:
        # TODO: use better one-hot tokenizer, more efficient
        # Map characters to ASCII integer indices
        targets = torch.tensor([[ord(c) for c in ref]], dtype=torch.long)
        hyp_indices = torch.tensor([[ord(c) for c in hyp]], dtype=torch.long)

        num_classes = max(max(ord(c) for c in ref + hyp) + 1, 1024)  # Ensure at least 1024 classes

        # Simulate model softmax outputs using one-hot encoding over the ASCII vocabulary
        preds = torch.nn.functional.one_hot(hyp_indices, num_classes=num_classes).float()
        return float(diff_chrf_tensor(preds, targets).item())
    except Exception as e:
        print(f"Error computing diff_chrf_unicode for ref: {ref}, hyp: {hyp}. Error: {e}")
        return 0.0


testset = [
    ("The cat is on the mat.", "The cat is on the mat."),
    ("The cat is on the mat.", "The cat was on the mat."),
    ("The man is walking.", "The man is running."),
    ("I saw a man with a telescope.", "With a telescoe I saw a man."),
]

for ref_str, hyp_str in testset:
    print(
        basic_chrf(ref_str, hyp_str),
        diff_chrf_unicode(ref_str, hyp_str)
    )

# %%


from differentiable_chrf.utils import get_data_raw
from differentiable_chrf.utils import evaluate_ordering

testset = get_data_raw()[:100]
basic_chrf_y = [
    [basic_chrf(item.ref, hyp) for hyp in item.tgts]
    for item in testset
]
diff_chrf_y = [
    [diff_chrf_unicode(item.ref, hyp) for hyp in item.tgts]
    for item in testset
]
print("Average correlation:", evaluate_ordering(basic_chrf_y, diff_chrf_y))

# %%

import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "serif"

plt.scatter(
    [y for line in basic_chrf_y for y in line],
    [y for line in diff_chrf_y for y in line],
    color="black",
    s=10,
    marker=".",
)
plt.gca().spines[["top", "right"]].set_visible(False)
plt.xlabel("Basic chrF")
plt.ylabel("Differentiable chrF")
plt.show()