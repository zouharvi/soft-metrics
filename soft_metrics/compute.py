import collections
import math
import statistics
from typing import Callable
from soft_metrics import utils
import torch


def soft_match(
    hyp: torch.Tensor, # (len_h, Sigma/Vocab)
    ref: torch.Tensor, # (len_r, Sigma/Vocab)
    n: int,
    clipped: bool,
) -> torch.Tensor:
    """
    Differentiable match computation
    """
    
    len_r, _ = ref.shape
    len_h, _ = hyp.shape
    
    if len_h < n or len_r < n:
        return torch.tensor(0.0)

    # compute character-level match probabilities between all pairs of positions.
    # char_matches[i, j] = probability that hyp[i] and ref[j] are the same character
    char_matches = hyp @ ref.T  # (len_h, len_r)
    
    # compute n-gram match probabilities.
    # multiply the character match probabilities over the n-gram length
    ngram_matches = torch.ones(len_h - n + 1, len_r - n + 1)
    # ngram_matches[i, j] = probability of exact match between hyp[i:i+n] and ref[j:j+n]
    for k in range(n):
        ngram_matches = ngram_matches * char_matches[k : k + len_h - n + 1, k : k + len_r - n + 1]

    if clipped:
        # # old heuristics that normalizes at most 1.0 from hyp or ref side
        # hyp_matches = ngram_matches.sum(dim=1).clamp(max=1.0).sum()
        # ref_matches = ngram_matches.sum(dim=0).clamp(max=1.0).sum()
        # return torch.min(hyp_matches, ref_matches)
        
        # we need the count of each hypothesis n-gram within the hypothesis itself (C_h)
        hyp_char_matches = hyp @ hyp.T
        hyp_ngram_matches = torch.ones(len_h - n + 1, len_h - n + 1, device=hyp.device)
        for k in range(n):
            hyp_ngram_matches = hyp_ngram_matches * hyp_char_matches[k : k + len_h - n + 1, k : k + len_h - n + 1]
            
        c_h = hyp_ngram_matches.sum(dim=1)  # Expected count in hyp for each hyp position
        c_r = ngram_matches.sum(dim=1)      # Expected count in ref for each hyp position
        
        # each position's contribution is C_r / max(C_h, C_r).
        # summing this over all hypothesis positions gives the raw clipped matches.
        raw_match = (c_r / torch.maximum(c_h, c_r).clamp(min=1e-8)).sum()
        
        # a clipped match must not exceed the unclipped sum, 
        # nor the total possible n-grams in the hypothesis or reference.
        unclipped_match = ngram_matches.sum()
        max_possible = min(len_h - n + 1, len_r - n + 1)
        return torch.clamp(raw_match, max=torch.min(unclipped_match, torch.tensor(max_possible, dtype=raw_match.dtype, device=raw_match.device)))
    else:
        # compute total matches.
        # in a simple unclipped approximation, we just sum all match probabilities.
        return ngram_matches.sum()

def soft_precision(
    hyp: torch.Tensor, # (len_h, Sigma/Vocab)
    ref: torch.Tensor, # (len_r, Sigma/Vocab)
    n: int,
    clipped: bool,
) -> torch.Tensor:
    if hyp.shape[0] < n:
        return torch.tensor(0.0)
    # matches / number of possible n-grams in the hypothesis.
    return soft_match(hyp, ref, n=n, clipped=clipped) / (hyp.shape[0] - n + 1)


def soft_recall(
    hyp: torch.Tensor, # (len_h, Sigma/Vocab)
    ref: torch.Tensor, # (len_r, Sigma/Vocab)
    n: int,
    clipped: bool,
) -> torch.Tensor:
    if ref.shape[0] < n:
        return torch.tensor(0.0)
    # matches / number of possible n-grams in the reference.
    return soft_match(hyp, ref, n=n, clipped=clipped) / (ref.shape[0] - n + 1)


def soft_chrf(
    hyp: torch.Tensor, # (len_h, Sigma/Vocab)
    ref: torch.Tensor, # (len_r, Sigma/Vocab)
    N: int = 6,
    beta: float = 2.0,
    clipped: bool = True,
) -> torch.Tensor:
    """
    Differentiable chrF computation.
    """
    precisions_sum = torch.tensor(0.0, device=hyp.device, dtype=hyp.dtype)
    recalls_sum = torch.tensor(0.0, device=hyp.device, dtype=hyp.dtype)
    
    for n in range(1, N + 1):
        precisions_sum += soft_precision(hyp, ref, n=n, clipped=clipped)
        recalls_sum += soft_recall(hyp, ref, n=n, clipped=clipped)

    avg_precision = precisions_sum / N
    avg_recall = recalls_sum / N

    # compute F-score
    f_score = (1 + beta**2) * (avg_precision * avg_recall) / (beta**2 * avg_precision + avg_recall + 1e-8)
    
    return f_score

def hard_match(
    hyp: str | list[str],
    ref: str | list[str],
    n: int,
    clipped: bool,
) -> float:

    if len(hyp) < n or len(ref) < n:
        return 0.0

    # generate n-grams for reference and hypothesis
    ref_ngrams = [tuple(ref[i:i+n]) for i in range(len(ref) - n + 1)]
    hyp_ngrams = [tuple(hyp[i:i+n]) for i in range(len(hyp) - n + 1)]

    # count n-grams
    ref_counts = collections.Counter(ref_ngrams)
    hyp_counts = collections.Counter(hyp_ngrams)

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
        precisions_sum += hard_precision(hyp, ref, n=n, clipped=clipped)
        recalls_sum += hard_recall(hyp, ref, n=n, clipped=clipped)

    avg_precision = precisions_sum / N
    avg_recall = recalls_sum / N

    # compute F-score
    f_score = (1 + beta**2) * (avg_precision * avg_recall) / (beta**2 * avg_precision + avg_recall + 1e-8)
    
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
        hyp, ref, hard_chrf,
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
        hyp, ref, hard_bleu,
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
        hyp, ref, hard_rouge,
        samples=samples,
        tokenize=False,  # already "tokenized"
        n=n,
        clipped=clipped,
    )


def hard_rouge(
    hyp: str,
    ref: str,
    n: int = 1,
    clipped: bool = True,
    tokenize: bool = True,
) -> float:
    if tokenize:
        hyp = utils.tokenize(hyp) # type: ignore
        ref = utils.tokenize(ref) # type: ignore
    return hard_recall(hyp, ref, n=n, clipped=clipped)


def soft_rouge(
    hyp: torch.Tensor,
    ref: torch.Tensor,
    n: int = 1,
    clipped: bool = True,
) -> torch.Tensor:
    return soft_recall(hyp, ref, n=n, clipped=clipped)


def hard_bleu(
    hyp: str,
    ref: str,
    N: int = 4,
    clipped: bool = True,
    tokenize: bool = True,
) -> float:
    if tokenize:
        hyp = utils.tokenize(hyp) # type: ignore
        ref = utils.tokenize(ref) # type: ignore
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

    # Use effective order (divide by the number of orders actually computed)
    effective_n = min(N, len_h, len_r)
    if effective_n == 0:
        return 0.0
        
    return brevity * math.exp(log_precisions_sum / effective_n)


def soft_bleu(
    hyp: torch.Tensor,
    ref: torch.Tensor,
    N: int = 4,
    clipped: bool = True,
) -> torch.Tensor:
    len_h = hyp.shape[0]
    len_r = ref.shape[0]

    if len_h == 0 or len_r == 0:
        return torch.tensor(0.0, device=hyp.device)

    brevity = 1.0 if len_h > len_r else math.exp(1 - len_r / len_h)

    log_precisions_sum = torch.tensor(0.0, device=hyp.device)
    smooth_value = 1.0
    for n in range(1, N + 1):
        total_ngrams = len_h - n + 1
        if total_ngrams <= 0:
            break
            
        prec = soft_precision(hyp, ref, n=n, clipped=clipped)
        
        # apply smoothing softly: if prec is very small, fallback to smooth_value / total_ngrams
        if n == 1:
            log_precisions_sum += torch.log(prec + 1e-8)
        else:
            if prec.item() <= 1e-8:
                smooth_value *= 0.5
            smoothed_prec = smooth_value / total_ngrams
            # We use max to smoothly fallback when precision is exactly 0
            log_precisions_sum += torch.log(torch.clamp(prec, min=smoothed_prec))

    effective_n = min(N, len_h, len_r)
    if effective_n == 0:
        return torch.tensor(0.0, device=hyp.device)
        
    return brevity * torch.exp(log_precisions_sum / effective_n)
