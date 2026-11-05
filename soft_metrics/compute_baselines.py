import math

import torch

from soft_metrics.compute import ngram_match_matrices

WANG_WEIGHTS = (0.1, 0.3, 0.3, 0.3)


def expected_overlaps(
    hyp: torch.Tensor, ref: torch.Tensor, N: int
) -> list[torch.Tensor]:
    overlaps = []
    for matches, ref_matches in zip(
        ngram_match_matrices(hyp, ref, N), ngram_match_matrices(ref, ref, N)
    ):
        counts = ref_matches.sum(-1)
        others = 1 + matches.sum(0, keepdim=True) - matches
        overlaps.append((matches / counts * (counts / others).clamp(max=1.0)).sum())
    return overlaps


def zhukov_loss(
    hyp: torch.Tensor, ref: torch.Tensor, N: int = 4, smooth: bool = False
) -> torch.Tensor:
    precisions = [
        (overlap + 1) / (hyp.shape[0] - n + 2)
        if smooth
        else overlap / (hyp.shape[0] - n + 1)
        for n, overlap in enumerate(expected_overlaps(hyp, ref, N), start=1)
    ]
    return -torch.stack(precisions).add(1e-8).log().mean().exp()


def wang_loss(
    hyp: torch.Tensor,
    ref: torch.Tensor,
    weights: tuple[float, ...] = WANG_WEIGHTS,
) -> torch.Tensor:
    overlaps = expected_overlaps(hyp, ref, len(weights))
    return -sum(
        weight * torch.log(overlap / (hyp.shape[0] - n) + 1e-8)
        for n, (weight, overlap) in enumerate(zip(weights, overlaps))
    )


def casas_matches(
    cross: torch.Tensor, hyp_self: torch.Tensor, ref_self: torch.Tensor
) -> torch.Tensor:
    hyp_valid = (1 - hyp_self.triu(1)).prod(0)
    ref_valid = (1 - ref_self.triu(1)).prod(0)
    hyp_counts = hyp_valid * hyp_self.sum(-1)
    ref_counts = ref_valid * ref_self.sum(-1)
    return torch.minimum(
        cross * hyp_counts[:, None] * ref_valid[None],
        cross * ref_counts[None] * hyp_valid[:, None],
    ).sum()


def casas_overlaps(hyp: torch.Tensor, ref: torch.Tensor, N: int) -> list[torch.Tensor]:
    return [
        casas_matches(cross, hyp_self, ref_self)
        for cross, hyp_self, ref_self in zip(
            ngram_match_matrices(hyp, ref, N),
            ngram_match_matrices(hyp, hyp, N),
            ngram_match_matrices(ref, ref, N),
        )
    ]


def casas_loss(
    hyp: torch.Tensor, ref: torch.Tensor, N: int = 4, eps: float = 1e-8
) -> torch.Tensor:
    precisions = [
        overlap / (hyp.shape[0] - n)
        for n, overlap in enumerate(casas_overlaps(hyp, ref, N))
    ]
    score = torch.stack(precisions).add(1e-8).log().mean().exp()
    return -torch.log(score + eps)


def bleu_from_overlaps(
    overlaps: list[torch.Tensor],
    hyp: torch.Tensor,
    ref: torch.Tensor,
    weights: tuple[float, ...],
) -> torch.Tensor:
    log_precisions = torch.stack(
        [(overlap / (hyp.shape[0] - n)).add(1e-8).log() for n, overlap in enumerate(overlaps)]
    )
    brevity = 1.0 if hyp.shape[0] > ref.shape[0] else math.exp(1 - ref.shape[0] / hyp.shape[0])
    used = log_precisions.new_tensor(weights[: len(overlaps)])
    return brevity * (used / used.sum() * log_precisions).sum().exp()


def zhukov_bleu(hyp: torch.Tensor, ref: torch.Tensor, N: int = 4) -> torch.Tensor:
    return bleu_from_overlaps(expected_overlaps(hyp, ref, N), hyp, ref, (1 / N,) * N)


def wang_bleu(
    hyp: torch.Tensor,
    ref: torch.Tensor,
    weights: tuple[float, ...] = WANG_WEIGHTS,
) -> torch.Tensor:
    return bleu_from_overlaps(
        expected_overlaps(hyp, ref, len(weights)), hyp, ref, weights
    )


def casas_bleu(hyp: torch.Tensor, ref: torch.Tensor, N: int = 4) -> torch.Tensor:
    return bleu_from_overlaps(casas_overlaps(hyp, ref, N), hyp, ref, (1 / N,) * N)


def soft_dtw_loss(
    hyp: torch.Tensor, ref: torch.Tensor, gamma: float = 0.1
) -> torch.Tensor:
    cost = (
        (hyp * hyp).sum(-1, keepdim=True)
        + (ref * ref).sum(-1)[None]
        - 2 * hyp @ ref.transpose(-2, -1)
    )
    m, n = cost.shape
    before = previous = cost.new_full((m + 1,), math.inf)
    for diagonal in range(m + n - 1):
        rows = torch.arange(
            max(0, diagonal - n + 1), min(diagonal, m - 1) + 1, device=cost.device
        )
        values = cost[rows, diagonal - rows]
        if diagonal > 0:
            neighbours = torch.stack([before[rows], previous[rows], previous[rows + 1]])
            values = values - gamma * torch.logsumexp(-neighbours / gamma, dim=0)
        current = cost.new_full((m + 1,), math.inf).index_copy(0, rows + 1, values)
        before, previous = previous, current
    return previous[m] / n
