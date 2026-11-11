import collections
import functools
import math
import statistics
from collections.abc import Callable
from typing import Literal

import torch

from soft_metrics import utils

APPROX = Literal["upper", "lower", "center"]


def ngram_match_matrices(
    a: torch.Tensor,
    b: torch.Tensor,
    N: int,
) -> list[torch.Tensor]:
    char_matches = a @ b.transpose(-2, -1)
    matrices = []
    ngram_matches = char_matches
    for n in range(1, min(N, a.shape[-2], b.shape[-2]) + 1):
        if n > 1:
            ngram_matches = (
                ngram_matches[..., :-1, :-1] * char_matches[..., n - 1 :, n - 1 :]
            )
        matrices.append(ngram_matches)
    return matrices


def soft_matches(
    hyp: torch.Tensor,
    ref: torch.Tensor,
    N: int,
    clipped: bool,
    approx: APPROX = "center",
    hyp_lengths: torch.Tensor | None = None,
    ref_lengths: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    ref_matrices = ngram_match_matrices(hyp, ref, N)
    if clipped:
        matches = [
            soft_match_clip(
                ngram_matches,
                ref_ngram_matches,
                approx,
                min(ngram_matches.shape[-2:])
                if hyp_lengths is None or ref_lengths is None
                else torch.minimum(hyp_lengths, ref_lengths) - n + 1,
            )
            for n, (ngram_matches, ref_ngram_matches) in enumerate(
                zip(ref_matrices, ngram_match_matrices(ref, ref, N)), start=1
            )
        ]
    else:
        matches = [ngram_matches.sum((-2, -1)) for ngram_matches in ref_matrices]
    return matches + [hyp.new_zeros(hyp.shape[:-2])] * (N - len(matches))


def soft_match(
    hyp: torch.Tensor,  # (len_h, Sigma/Vocab)
    ref: torch.Tensor,  # (len_r, Sigma/Vocab)
    n: int,
    clipped: bool,
    approx: APPROX = "center",
) -> torch.Tensor:
    """
    Differentiable match computation with variable bounding strategy
    """
    return soft_matches(hyp, ref, n, clipped=clipped, approx=approx)[n - 1]


def soft_match_positions(
    ngram_matches: torch.Tensor,
    ref_ngram_matches: torch.Tensor,
    approx: APPROX,
) -> torch.Tensor:
    diagonal = torch.eye(
        ref_ngram_matches.shape[-1], dtype=torch.bool, device=ref_ngram_matches.device
    )
    ref_ngram_matches = ref_ngram_matches.masked_fill(diagonal, 1.0)
    c_h = ngram_matches.sum(dim=-2)
    c_r = ref_ngram_matches.sum(dim=-1)

    if approx == "upper":
        raw_match_tensor = torch.minimum(c_h, c_r)
    else:
        var_h = (ngram_matches * (1.0 - ngram_matches)).sum(dim=-2)
        var_r = (ref_ngram_matches * (1.0 - ref_ngram_matches)).sum(dim=-1)

        diff = c_h - c_r
        sqrt_term = torch.sqrt(diff**2 + var_h + var_r + 1e-8)
        lb_match = 0.5 * (c_h + c_r - sqrt_term)
        lb_match = torch.clamp(lb_match, min=0.0)

        if approx == "lower":
            raw_match_tensor = lb_match
        elif approx == "center":
            ub_match = torch.minimum(c_h, c_r)
            raw_match_tensor = 0.5 * (ub_match + lb_match)
        else:
            raise ValueError(f"Unknown approx: {approx}")

    return raw_match_tensor / torch.clamp(c_r, min=1e-8)


def soft_position_matches(
    hyp: torch.Tensor,
    ref: torch.Tensor,
    N: int = 6,
    approx: APPROX = "center",
) -> list[torch.Tensor]:
    return [
        (
            ngram_matches
            / ngram_matches.sum(dim=-2, keepdim=True).clamp(min=1e-8)
            * soft_match_positions(ngram_matches, ref_ngram_matches, approx)[
                ..., None, :
            ]
        ).sum(dim=-1)
        for ngram_matches, ref_ngram_matches in zip(
            ngram_match_matrices(hyp, ref, N), ngram_match_matrices(ref, ref, N)
        )
    ]


def soft_char_matches(positions: list[torch.Tensor], length: int) -> torch.Tensor:
    total = positions[0].new_zeros(length)
    count = positions[0].new_zeros(length)
    for n, matches in enumerate(positions, start=1):
        for offset in range(n):
            total[offset : offset + len(matches)] += matches
            count[offset : offset + len(matches)] += 1
    return total / count


def soft_match_clip(
    ngram_matches: torch.Tensor,
    ref_ngram_matches: torch.Tensor,
    approx: APPROX,
    max_possible: int | torch.Tensor,
) -> torch.Tensor:
    raw_match = soft_match_positions(ngram_matches, ref_ngram_matches, approx).sum(
        dim=-1
    )

    unclipped_match = ngram_matches.sum((-2, -1))
    if isinstance(max_possible, torch.Tensor):
        max_possible = max_possible.clamp(min=0).to(raw_match.dtype)
    else:
        max_possible = torch.tensor(
            max_possible, dtype=raw_match.dtype, device=raw_match.device
        )
    return torch.clamp(raw_match, max=torch.minimum(unclipped_match, max_possible))


def soft_precision(
    hyp: torch.Tensor,
    ref: torch.Tensor,
    n: int,
    clipped: bool,
    approx: APPROX = "center",
) -> torch.Tensor:
    if hyp.shape[0] < n:
        return torch.tensor(0.0, device=hyp.device)
    return soft_match(hyp, ref, n=n, clipped=clipped, approx=approx) / (
        hyp.shape[0] - n + 1
    )


def soft_recall(
    hyp: torch.Tensor,
    ref: torch.Tensor,
    n: int,
    clipped: bool,
    approx: APPROX = "center",
) -> torch.Tensor:
    if ref.shape[0] < n:
        return torch.tensor(0.0, device=hyp.device)
    return soft_match(hyp, ref, n=n, clipped=clipped, approx=approx) / (
        ref.shape[0] - n + 1
    )


def ngram_ratio(
    match: torch.Tensor, length: int | torch.Tensor, n: int
) -> torch.Tensor | float:
    if isinstance(length, int):
        return match / (length - n + 1) if length >= n else 0.0
    return torch.where(length >= n, match / (length - n + 1).clamp(min=1), 0.0)


def soft_chrf(
    hyp: torch.Tensor,
    ref: torch.Tensor,
    N: int = 6,
    beta: float = 2.0,
    clipped: bool = True,
    approx: APPROX = "center",
    hyp_lengths: torch.Tensor | None = None,
    ref_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    precisions_sum = hyp.new_zeros(hyp.shape[:-2])
    recalls_sum = hyp.new_zeros(hyp.shape[:-2])

    matches = soft_matches(
        hyp,
        ref,
        N,
        clipped=clipped,
        approx=approx,
        hyp_lengths=hyp_lengths,
        ref_lengths=ref_lengths,
    )
    for n, match in enumerate(matches, start=1):
        precisions_sum += ngram_ratio(
            match, hyp.shape[-2] if hyp_lengths is None else hyp_lengths, n
        )
        recalls_sum += ngram_ratio(
            match, ref.shape[-2] if ref_lengths is None else ref_lengths, n
        )

    avg_precision = precisions_sum / N
    avg_recall = recalls_sum / N

    f_score = (
        (1 + beta**2)
        * (avg_precision * avg_recall)
        / (beta**2 * avg_precision + avg_recall + 1e-8)
    )
    return f_score


@functools.lru_cache(maxsize=4096)
def ngram_counts(x: tuple[str, ...], n: int) -> collections.Counter:
    return collections.Counter(x[i : i + n] for i in range(len(x) - n + 1))


def hard_match(
    hyp: str | list[str],
    ref: str | list[str],
    n: int,
    clipped: bool,
) -> float:

    if len(hyp) < n or len(ref) < n:
        return 0.0

    ref_counts = ngram_counts(tuple(ref), n)
    hyp_counts = ngram_counts(tuple(hyp), n)

    if clipped:
        return sum(min(ref_counts[ng], hyp_counts[ng]) for ng in hyp_counts)
    else:
        return sum(hyp_counts[ng] * ref_counts[ng] for ng in hyp_counts)


def hard_precision(
    hyp: str | list[str],
    ref: str | list[str],
    n: int,
    clipped: bool,
) -> float:
    """
    Compute standard precision for a specific n-gram length `n`.
    """
    if len(hyp) < n:
        return 0.0

    return hard_match(hyp, ref, n=n, clipped=clipped) / (len(hyp) - n + 1)


def hard_recall(
    hyp: str | list[str],
    ref: str | list[str],
    n: int,
    clipped: bool,
) -> float:
    """
    Compute standard recall for a specific n-gram length `n`.
    """

    if len(ref) < n:
        return 0.0

    return hard_match(hyp, ref, n=n, clipped=clipped) / (len(ref) - n + 1)


def hard_chrf(
    hyp: str,
    ref: str,
    N: int = 6,
    beta: float = 2.0,
    clipped: bool = True,
):
    """
    Compute standard chrF score for a specific n-gram length `n`.
    """

    precisions_sum = 0.0
    recalls_sum = 0.0

    for n in range(1, N + 1):
        match = hard_match(hyp, ref, n=n, clipped=clipped)
        if len(hyp) >= n:
            precisions_sum += match / (len(hyp) - n + 1)
        if len(ref) >= n:
            recalls_sum += match / (len(ref) - n + 1)

    avg_precision = precisions_sum / N
    avg_recall = recalls_sum / N

    # compute F-score
    f_score = (
        (1 + beta**2)
        * (avg_precision * avg_recall)
        / (beta**2 * avg_precision + avg_recall + 1e-8)
    )

    return f_score


def hard_metric_expected(
    hyp: torch.Tensor,
    ref: torch.Tensor,
    metric_fn: Callable[[str, str], float],
    samples: int,
    **kwargs,
):
    """
    Compute expected value of a hard metric over probabilistic inputs.
    """
    assert samples > 0
    metrics = []
    for _ in range(samples):
        hyp_str = utils.sample_str_distribution(hyp)
        ref_str = utils.sample_str_distribution(ref)
        metrics.append(metric_fn(hyp_str, ref_str, **kwargs))
    return statistics.mean(metrics)


def reinforce_grad(
    probs: torch.Tensor,
    reward_fn: Callable[[torch.Tensor], float],
    samples: int,
) -> torch.Tensor:
    with torch.no_grad():
        sampled = torch.multinomial(probs, samples, replacement=True).T
        rewards = torch.tensor([reward_fn(s) for s in sampled])
        sampled_one_hot = torch.nn.functional.one_hot(
            sampled, num_classes=probs.shape[1]
        ).float()
        return (
            (rewards - rewards.mean()).view(samples, 1, 1) * (sampled_one_hot - probs)
        ).mean(dim=0)


def hard_chrf_expected(
    hyp: torch.Tensor,
    ref: torch.Tensor,
    samples: int = 100,
    N: int = 6,
    beta: float = 2.0,
    clipped: bool = True,
) -> float:
    """
    Compute expected value of hard chrF over probabilistic inputs.
    """
    return hard_metric_expected(
        hyp,
        ref,
        hard_chrf,
        samples=samples,
        N=N,
        beta=beta,
        clipped=clipped,
    )


def hard_bleu_expected(
    hyp: torch.Tensor,
    ref: torch.Tensor,
    samples: int = 100,
    N: int = 4,
    clipped: bool = True,
) -> float:
    """
    Compute expected value of hard BLEU over probabilistic inputs.
    """
    return hard_metric_expected(
        hyp,
        ref,
        hard_bleu,
        samples=samples,
        tokenize=False,  # already "tokenized"
        N=N,
        clipped=clipped,
    )


def hard_rouge_expected(
    hyp: torch.Tensor,
    ref: torch.Tensor,
    samples: int = 100,
    n: int = 1,
    clipped: bool = True,
) -> float:
    """
    Compute expected value of hard ROUGE over probabilistic inputs.
    """
    return hard_metric_expected(
        hyp,
        ref,
        hard_rouge,
        samples=samples,
        tokenize=False,  # already "tokenized"
        n=n,
        clipped=clipped,
    )


def hard_rouge(
    hyp: str | list[str],
    ref: str | list[str],
    n: int = 1,
    clipped: bool = True,
    tokenize: bool = True,
) -> float:
    if tokenize:
        hyp = utils.tokenize(hyp)  # type: ignore
        ref = utils.tokenize(ref)  # type: ignore
    return hard_recall(hyp, ref, n=n, clipped=clipped)


def soft_rouge(
    hyp: torch.Tensor,
    ref: torch.Tensor,
    n: int = 1,
    clipped: bool = True,
    approx: APPROX = "center",
) -> torch.Tensor:
    return soft_recall(hyp, ref, n=n, clipped=clipped, approx=approx)


def hard_bleu(
    hyp: str | list[str],
    ref: str | list[str],
    N: int = 4,
    clipped: bool = True,
    tokenize: bool = True,
) -> float:
    if tokenize:
        hyp = utils.tokenize(hyp)  # type: ignore
        ref = utils.tokenize(ref)  # type: ignore
    len_h = len(hyp)
    len_r = len(ref)

    if len_h == 0 or len_r == 0:
        return 0.0

    brevity = 1.0 if len_h > len_r else math.exp(1 - len_r / len_h)

    log_precisions_sum = 0.0
    smooth_value = 1.0
    for n in range(1, N + 1):
        total_ngrams = len_h - n + 1
        if total_ngrams <= 0:
            break

        prec = hard_precision(hyp, ref, n=n, clipped=clipped)

        if prec == 0.0:
            if n == 1:
                return 0.0
            smooth_value *= 0.5
            prec = smooth_value / total_ngrams

        log_precisions_sum += math.log(prec)

    effective_n = min(N, len_h)
    if effective_n == 0:
        return 0.0

    return brevity * math.exp(log_precisions_sum / effective_n)


def soft_bleu(
    hyp: torch.Tensor,
    ref: torch.Tensor,
    N: int = 4,
    clipped: bool = True,
    approx: APPROX = "center",
) -> torch.Tensor:
    len_h = hyp.shape[0]
    len_r = ref.shape[0]

    if len_h == 0 or len_r == 0:
        return torch.tensor(0.0, device=hyp.device)

    brevity = 1.0 if len_h > len_r else math.exp(1 - len_r / len_h)

    log_precisions_sum = torch.tensor(0.0, device=hyp.device)
    smooth_value = 1.0
    matches = soft_matches(hyp, ref, N, clipped=clipped, approx=approx)
    for n in range(1, N + 1):
        total_ngrams = len_h - n + 1
        if total_ngrams <= 0:
            break

        prec = matches[n - 1] / total_ngrams

        if n == 1:
            log_precisions_sum += torch.log(prec + 1e-12)
        else:
            if prec.item() == 0.0:
                smooth_value *= 0.5
                smoothed_prec = smooth_value / total_ngrams
                prec = torch.clamp(prec, min=smoothed_prec)
            log_precisions_sum += torch.log(prec + 1e-12)

    effective_n = min(N, len_h)
    if effective_n == 0:
        return torch.tensor(0.0, device=hyp.device)

    return brevity * torch.exp(log_precisions_sum / effective_n)
