import collections
import math

import torch

from soft_metrics.compute import ngram_match_matrices

WANG_WEIGHTS = (0.1, 0.3, 0.3, 0.3)


def zhukov_overlaps(hyp: torch.Tensor, ref: torch.Tensor, N: int) -> list[torch.Tensor]:
    len_h = hyp.shape[0]
    len_r = ref.shape[0]
    max_l = min(len_h, len_r)
    ref_ids = ref.argmax(dim=-1).tolist()
    a_1 = hyp[:, ref_ids]

    overlaps = []
    for n in range(1, min(N, len_h, len_r) + 1):
        if max_l - n + 1 <= 0:
            break
        cur = a_1[: max_l - (n - 1), : len_r - (n - 1)].clone()
        for i in range(1, n):
            mul = a_1[i : max_l - (n - 1 - i), i : len_r - (n - 1 - i)]
            cur = cur * mul

        current_length = len_r - n + 1
        cnt = collections.Counter(
            tuple(ref_ids[i + j] for j in range(n)) for i in range(current_length)
        )
        picked = set()
        occurrence = []
        for i in range(current_length):
            n_gram = tuple(ref_ids[i + j] for j in range(n))
            val = 0.0
            if n_gram not in picked:
                val = float(cnt[n_gram])
                picked.add(n_gram)
            occurrence.append(val)
        r_cnt = hyp.new_tensor(occurrence).unsqueeze(0)

        a_div = -cur + torch.sum(cur, dim=0, keepdim=True) + 1.0
        second_arg = r_cnt / a_div
        term = torch.minimum(cur, cur * second_arg)
        overlaps.append(term.sum())
    return overlaps


def first_occurrence(self_matches: torch.Tensor) -> torch.Tensor:
    return (1 - self_matches.triu(1)).prod(-2)


def batched_zhukov_overlaps(
    hyp: torch.Tensor, ref: torch.Tensor, N: int
) -> list[torch.Tensor]:
    overlaps = []
    for cross, ref_self in zip(
        ngram_match_matrices(hyp, ref, N), ngram_match_matrices(ref, ref, N)
    ):
        counts = ref_self.sum(-1) * first_occurrence(ref_self)
        others = cross.sum(-2, keepdim=True) - cross + 1
        overlaps.append(
            torch.minimum(cross, cross * counts[..., None, :] / others).sum((-2, -1))
        )
    return overlaps


def expected_overlaps(
    hyp: torch.Tensor, ref: torch.Tensor, N: int
) -> list[torch.Tensor]:
    overlaps = []
    for matches, ref_matches in zip(
        ngram_match_matrices(hyp, ref, N), ngram_match_matrices(ref, ref, N)
    ):
        counts = ref_matches.sum(-1).clamp(min=1)[..., None, :]
        others = 1 + matches.sum(-2, keepdim=True) - matches
        overlaps.append(
            (matches / counts * (counts / others).clamp(max=1.0)).sum((-2, -1))
        )
    return overlaps


def order_masks(
    lengths: torch.Tensor, orders: int
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = torch.arange(orders, device=lengths.device)
    valid = lengths[:, None] > offsets
    return valid, (lengths[:, None] - offsets).clamp(min=1)


def zhukov_loss(
    hyp: torch.Tensor,
    ref: torch.Tensor,
    N: int = 4,
    smooth: bool = False,
    batched: bool = False,
    lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    if batched:
        assert lengths is not None
        overlaps = torch.stack(batched_zhukov_overlaps(hyp, ref, N), dim=-1)
        valid, totals = order_masks(lengths, overlaps.shape[-1])
        precisions = (overlaps + 1) / (totals + 1) if smooth else overlaps / totals
        logs = precisions.add(1e-8).log() * valid
        return -(logs.sum(-1) / valid.sum(-1)).exp()
    precisions = [
        (overlap + 1) / (hyp.shape[0] - n + 2)
        if smooth
        else overlap / (hyp.shape[0] - n + 1)
        for n, overlap in enumerate(zhukov_overlaps(hyp, ref, N), start=1)
    ]
    return -torch.stack(precisions).add(1e-8).log().mean().exp()


def wang_loss(
    hyp: torch.Tensor,
    ref: torch.Tensor,
    weights: tuple[float, ...] = WANG_WEIGHTS,
    batched: bool = False,
    lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    overlaps = expected_overlaps(hyp, ref, len(weights))
    if batched:
        assert lengths is not None
        stacked = torch.stack(overlaps, dim=-1)
        valid, totals = order_masks(lengths, stacked.shape[-1])
        logs = (stacked / totals).add(1e-8).log() * valid
        return -(logs * hyp.new_tensor(weights[: stacked.shape[-1]])).sum(-1)
    return -sum(
        (
            weight * torch.log(overlap / (hyp.shape[0] - n) + 1e-8)
            for n, (weight, overlap) in enumerate(zip(weights, overlaps))
        ),
        hyp.new_zeros(()),
    )


def casas_matches(
    cross: torch.Tensor, hyp_self: torch.Tensor, ref_self: torch.Tensor
) -> torch.Tensor:
    hyp_valid = first_occurrence(hyp_self)
    ref_valid = first_occurrence(ref_self)
    hyp_counts = hyp_valid * hyp_self.sum(-1)
    ref_counts = ref_valid * ref_self.sum(-1)
    return torch.minimum(
        cross * hyp_counts[..., :, None] * ref_valid[..., None, :],
        cross * ref_counts[..., None, :] * hyp_valid[..., :, None],
    ).sum((-2, -1))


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
    hyp: torch.Tensor,
    ref: torch.Tensor,
    N: int = 4,
    eps: float = 1e-8,
    batched: bool = False,
    lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    if batched:
        assert lengths is not None
        overlaps = torch.stack(casas_overlaps(hyp, ref, N), dim=-1)
        valid, totals = order_masks(lengths, overlaps.shape[-1])
        logs = (overlaps / totals).add(1e-8).log() * valid
        return -((logs.sum(-1) / valid.sum(-1)).exp() + eps).log()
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
    if not overlaps:
        return hyp.new_zeros(())
    log_precisions = torch.stack(
        [
            (overlap / (hyp.shape[0] - n)).add(1e-8).log()
            for n, overlap in enumerate(overlaps)
        ]
    )
    brevity = (
        1.0
        if hyp.shape[0] > ref.shape[0]
        else math.exp(1 - ref.shape[0] / hyp.shape[0])
    )
    used = log_precisions.new_tensor(weights[: len(overlaps)])
    return brevity * (used / used.sum() * log_precisions).sum().exp()


def zhukov_bleu(hyp: torch.Tensor, ref: torch.Tensor, N: int = 4) -> torch.Tensor:
    return bleu_from_overlaps(zhukov_overlaps(hyp, ref, N), hyp, ref, (1 / N,) * N)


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
