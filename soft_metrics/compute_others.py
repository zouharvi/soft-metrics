import math

import torch


def _get_ngram_matches(hyp: torch.Tensor, ref: torch.Tensor, n: int) -> torch.Tensor:
    len_h, _ = hyp.shape
    len_r, _ = ref.shape
    if len_h < n or len_r < n:
        return torch.tensor(0.0, device=hyp.device)
    char_matches = hyp @ ref.T
    ngram_matches = torch.ones(len_h - n + 1, len_r - n + 1, device=hyp.device)
    for k in range(n):
        ngram_matches = ngram_matches * char_matches[k : k + len_h - n + 1, k : k + len_r - n + 1]
    return ngram_matches

def soft_bleu_lower_zhukov(hyp: torch.Tensor, ref: torch.Tensor, N: int = 4) -> torch.Tensor:
    """
    Implements a differentiable lower bound for expected BLEU score.
    (Zhukov et al., 2017)
    """
    len_h, _ = hyp.shape
    len_r, _ = ref.shape
    if len_h == 0 or len_r == 0:
        return torch.tensor(0.0, device=hyp.device)
    
    brevity = 1.0 if len_h > len_r else math.exp(1 - len_r / len_h)
    log_precisions_sum = torch.tensor(0.0, device=hyp.device)
    
    for n in range(1, N + 1):
        total_ngrams = len_h - n + 1
        if total_ngrams <= 0:
            break
        
        ngram_matches = _get_ngram_matches(hyp, ref, n)
        hyp_ngram_matches = _get_ngram_matches(hyp, hyp, n)
        
        c_r = ngram_matches.sum(dim=1)
        c_h = hyp_ngram_matches.sum(dim=1)
        
        match_sum = torch.minimum(c_h, c_r).sum()
        prec = match_sum / total_ngrams
        log_precisions_sum += torch.log(prec + 1e-8)
            
    effective_n = min(N, len_h, len_r)
    if effective_n == 0:
        return torch.tensor(0.0, device=hyp.device)
    return brevity * torch.exp(log_precisions_sum / effective_n)


def soft_bleu_casas(hyp: torch.Tensor, ref: torch.Tensor, N: int = 4) -> torch.Tensor:
    """
    Implements the differentiable BLEU loss using expected unclipped n-gram overlap.
    (Casas et al., 2018)
    """
    len_h, _ = hyp.shape
    len_r, _ = ref.shape
    if len_h == 0 or len_r == 0:
        return torch.tensor(0.0, device=hyp.device)
    
    brevity = 1.0 if len_h > len_r else math.exp(1 - len_r / len_h)
    log_precisions_sum = torch.tensor(0.0, device=hyp.device)
    
    for n in range(1, N + 1):
        total_ngrams = len_h - n + 1
        if total_ngrams <= 0:
            break
        
        ngram_matches = _get_ngram_matches(hyp, ref, n)
        match_sum = ngram_matches.sum()
        prec = match_sum / total_ngrams
        log_precisions_sum += torch.log(prec + 1e-8)
            
    effective_n = min(N, len_h, len_r)
    if effective_n == 0:
        return torch.tensor(0.0, device=hyp.device)
    return brevity * torch.exp(log_precisions_sum / effective_n)


def soft_bleu_wang(hyp: torch.Tensor, ref: torch.Tensor, N: int = 4) -> torch.Tensor:
    """
    Implements Differentiable Expected BLEU (DEBLEU).
    (Wang et al., 2019)
    """
    len_h, _ = hyp.shape
    len_r, _ = ref.shape
    if len_h == 0 or len_r == 0:
        return torch.tensor(0.0, device=hyp.device)
    
    brevity = 1.0 if len_h > len_r else math.exp(1 - len_r / len_h)
    log_precisions_sum = torch.tensor(0.0, device=hyp.device)
    
    for n in range(1, N + 1):
        total_ngrams = len_h - n + 1
        if total_ngrams <= 0:
            break
        
        ngram_matches = _get_ngram_matches(hyp, ref, n)
        # Wang approximates by taking the max matching over the reference
        match_sum = ngram_matches.max(dim=1).values.sum()
        
        prec = match_sum / total_ngrams
        log_precisions_sum += torch.log(prec + 1e-8)
            
    effective_n = min(N, len_h, len_r)
    if effective_n == 0:
        return torch.tensor(0.0, device=hyp.device)
    return brevity * torch.exp(log_precisions_sum / effective_n)
