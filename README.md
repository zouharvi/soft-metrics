# Soft Metrics: Continuous Relaxations of ChrF, BLEU, and ROUGE <br> [![PyPI version](https://badgen.net/pypi/v/soft-metrics/)](https://pypi.org/project/soft-metrics/) [![PyPI download/month](https://img.shields.io/pypi/dm/soft-metrics.svg)](https://pypi.org/project/soft-metrics/) [![PyPI license](https://badgen.net/pypi/license/soft-metrics/)](https://pypi.org/project/soft-metrics/) [![release status](https://github.com/zouharvi/soft-metrics/actions/workflows/release.yml/badge.svg)](https://github.com/zouharvi/soft-metrics/actions/workflows/release.yml) [![arXiv](https://img.shields.io/badge/arXiv-2612.34587-b31b1b.svg?style=flat)](https://arxiv.org/abs/2612.34587) [![trailer](https://img.shields.io/badge/🎥%20trailer-F00.svg)](https://youtu.be/pbknxZ6gFo8)

> **Abstract:**
> Automatic surface-level metrics such as ChrF, BLEU, and ROUGE are widely used to measure text output quality.
> However, their discrete operations make them non-differentiable.
> This means we cannot use them directly for model optimization or gradient-based analysis.
> This work presents soft-ChrF, soft-BLEU, and soft-ROUGE as continuous approximations of their "hard" counterparts, replacing discrete n-gram matching with expected n-gram counts.
> We show that the soft metrics are equivalent to the hard versions in deterministic cases.
> On probabilistic inputs, they align with expected hard scores and provide gradient directions matching REINFORCE, at substantially lower computational cost.

This repository contains the experiment scripts and package for the paper [Soft Metrics: Continuous Relaxations of ChrF, BLEU, and ROUGE](https://arxiv.org/abs/2612.34587).

## Installation

Install the package from PyPI:
```bash
pip install soft-metrics
```

## Quickstart & Examples

### 1. Scoring discrete strings and probability distributions

Each soft metric takes hypothesis and reference tensors of shape `(seq_len, vocab_size)` containing position-wise categorical probability distributions over characters (for ChrF) or tokens (for BLEU and ROUGE).
Both tensors must share the same vocabulary column ordering.

```python
import soft_metrics
import torch

torch.manual_seed(0)

hyp_str = "The agile brownish foxie."
ref_str = "The quick brown fox."
vocab = sorted(set(hyp_str + ref_str))

hyp_p = soft_metrics.str_to_tensor(hyp_str, vocab=vocab)
ref_p = soft_metrics.str_to_tensor(ref_str, vocab=vocab)

# Deterministic inputs match hard ChrF (0.3652)
# Choose approx="center" (default), "upper", or "lower"
print(soft_metrics.soft_chrf(hyp_p, ref_p, approx="center").item())  # 0.3652
print(soft_metrics.hard_chrf(hyp_str, ref_str))                      # 0.3652

# Probabilistic inputs approximate expected hard ChrF without Monte Carlo sampling
hyp_noisy = hyp_p + torch.rand_like(hyp_p) / 50
hyp_noisy = hyp_noisy / hyp_noisy.sum(dim=1, keepdim=True)
ref_noisy = ref_p + torch.rand_like(ref_p) / 50
ref_noisy = ref_noisy / ref_noisy.sum(dim=1, keepdim=True)

print(soft_metrics.soft_chrf(hyp_noisy, ref_noisy).item())               # 0.1850
print(soft_metrics.hard_chrf_expected(hyp_noisy, ref_noisy, samples=100)) # 0.2006
```

For word-level `soft_bleu` and `soft_rouge`, tokenize strings into word lists before building the shared vocabulary:

```python
from soft_metrics.utils import tokenize

hyp_tok = tokenize("the doggie runs very fast")
ref_tok = tokenize("the dog runs very fast")
word_vocab = sorted(set(hyp_tok + ref_tok))

hyp_w = soft_metrics.str_to_tensor(hyp_tok, vocab=word_vocab)
ref_w = soft_metrics.str_to_tensor(ref_tok, vocab=word_vocab)

print(soft_metrics.soft_bleu(hyp_w, ref_w).item())      # 0.4273
print(soft_metrics.soft_rouge(hyp_w, ref_w, n=1).item()) # 0.8000
```

### 2. Differentiable loss for gradient-based optimization

Because all operations are continuous and built in PyTorch, gradients propagate directly through `softmax` probabilities back to model logits:

```python
import soft_metrics
import torch

ref_str = "The quick brown fox."
vocab = sorted(set(ref_str))
ref_p = soft_metrics.str_to_tensor(ref_str, vocab=vocab)

torch.manual_seed(42)
logits = torch.randn(len(ref_str), len(vocab), requires_grad=True)
optimizer = torch.optim.Adam([logits], lr=0.1)

for _ in range(300):
    optimizer.zero_grad()
    probs = logits.softmax(dim=-1)
    loss = 1.0 - soft_metrics.soft_chrf(probs, ref_p, approx="upper")
    loss.backward()
    optimizer.step()

decoded = "".join(vocab[i] for i in logits.argmax(dim=-1).tolist())
print(decoded, soft_metrics.hard_chrf(decoded, ref_str))
```

### 3. Batched scoring and position-level error localization

`soft_metrics.compute_toy` provides batched `soft_chrf` with length masking as well as per-position character match scores (`soft_position_matches`, `soft_char_matches`) for token- or character-level error attribution:

```python
import soft_metrics
from soft_metrics.compute_toy import soft_char_matches, soft_chrf, soft_position_matches
import torch

hyp_str = "The agile fox."
ref_str = "The quick fox."
vocab = sorted(set(hyp_str + ref_str))
hyp_p = soft_metrics.str_to_tensor(hyp_str, vocab=vocab)
ref_p = soft_metrics.str_to_tensor(ref_str, vocab=vocab)

# Per-character match attribution in the hypothesis
pos_matches = soft_position_matches(hyp_p, ref_p, N=6, approx="center")
char_scores = soft_char_matches(pos_matches, len(hyp_str))
for ch, score in zip(hyp_str, char_scores.tolist()):
    print(f"{ch!r}: {score:.2f}")

# Batched soft-ChrF with explicit sequence lengths
batch_hyp = torch.stack([hyp_p, ref_p])
batch_ref = torch.stack([ref_p, ref_p])
lengths = torch.tensor([len(hyp_str), len(ref_str)])
print(soft_chrf(batch_hyp, batch_ref, hyp_lengths=lengths, ref_lengths=lengths))
```

### 4. Subword-to-character conversion for BPE / SentencePiece models

To apply character-level `soft_chrf` to models producing subword distributions `(num_tokens, subword_vocab_size)`, `soft_metrics.subword_to_char_seqs` converts subword distributions into character distributions via exact dynamic programming or fast stochastic path marginalization:

```python
import torch
from soft_metrics.subword_to_char_seqs import (
    efficient_subword_to_char,
    naive_subword_to_char,
    top_p_sample_sequences,
)

# Example subword vocabulary: 0="<eos>", 1="the ", 2="a ", 3="fox"
# Character IDs: 0="<eos>", 1=" ", 2="a", 3="e", 4="f", 5="h", 6="o", 7="t", 8="x"
token_to_char_ids = {
    0: [0],
    1: [7, 5, 3, 1],
    2: [2, 1],
    3: [4, 6, 8],
}
char_vocab_size = 9

subword_probs = torch.tensor([
    [0.0, 0.8, 0.2, 0.0],
    [0.0, 0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0, 0.0],
], requires_grad=True)

# Exact dynamic programming conversion: O(V * L^2 * m^2)
char_probs_exact = naive_subword_to_char(
    subword_probs, [], token_to_char_ids, char_vocab_size
)

# Stochastic path-marginalized conversion: linear in sequence length L
paths = top_p_sample_sequences(subword_probs.detach(), p=0.95, k=32, eos_token_id=0)
char_probs_approx = efficient_subword_to_char(
    subword_probs, paths, token_to_char_ids, char_vocab_size
)
```

## API Overview

| Function | Module | Description |
| :--- | :--- | :--- |
| `soft_chrf(hyp, ref, N=6, beta=2.0, clipped=True, approx="center")` | `soft_metrics` | Differentiable character *n*-gram F-score (`approx` in `"upper"`, `"center"`, `"lower"`). |
| `soft_bleu(hyp, ref, N=4, clipped=True, approx="center")` | `soft_metrics` | Differentiable word/token *n*-gram BLEU with brevity penalty. |
| `soft_rouge(hyp, ref, n=1, clipped=True, approx="center")` | `soft_metrics` | Differentiable word/token *n*-gram recall (ROUGE-*n*). |
| `hard_chrf`, `hard_bleu`, `hard_rouge` | `soft_metrics` | Discrete string implementations matching the soft formulations. |
| `hard_chrf_expected`, `hard_bleu_expected`, `hard_rouge_expected` | `soft_metrics` | Monte Carlo expected hard metrics over probabilistic tensors (`samples=100`). |
| `zhukov_bleu`, `casas_bleu`, `wang_bleu` | `soft_metrics` | Prior continuous BLEU approximations (and `*_loss` variants in `soft_metrics.compute_others`). |
| `str_to_tensor(x, vocab=None)`, `tokenize(x)` | `soft_metrics` | One-hot encode a string or token sequence `(len(x), len(vocab))` and whitespace-tokenize strings. |
| `soft_chrf(..., hyp_lengths=..., ref_lengths=...)` | `soft_metrics.compute_toy` | Batched soft-ChrF supporting padded 3D tensors `(batch, len, vocab)`. |
| `soft_position_matches`, `soft_char_matches` | `soft_metrics` | Per-position *n*-gram and character match scores for error localization. |
| `naive_subword_to_char`, `efficient_subword_to_char` | `soft_metrics` | Exact DP and stochastic path-based subword-to-character distribution conversion. |
| `top_p_sample_sequences`, `token_to_char_probs` | `soft_metrics` | Nucleus path sampling and per-path character lattice construction. |

## Replicating the Paper

To replicate the main score and gradient experiments, clone the repository and run:

```bash
pip install -e .
python3 scripts/03-points_figure.py
python3 scripts/04-points_toml.py
python3 scripts/05-grads_toml.py
```

which generates experiment results in `computed/`.

Replicating the downstream applications requires extra dependencies and compute.
For training parameters and dataset details of each run, see `python3 scripts/12b-toy_example_tiny_mt.py --help` and the appendix of the paper.

```bash
pip install -e ".[dev]"
python3 scripts/12a-toy_example_distribution.py
python3 scripts/12b-toy_example_tiny_mt.py --loss ce --out-dir computed/toy_outputs/12b/ce
python3 scripts/12c-toy_example_attribution.py
python3 scripts/12-tables.py
```

## Citation

If you use this package or paper, please cite:

```bibtex
@misc{zouhar2026softmetrics,
	title={Soft Metrics: Continuous Relaxations of {ChrF}, {BLEU}, and {ROUGE}},
	author={Vil{\'e}m Zouhar and Niyati Bafna and Maike Z{\"u}fle and Evgeniia Tokarchuk and Pinzhen Chen and B{\'e}ni Egressy},
	year={2026},
	eprint={2612.34587},
	archivePrefix={arXiv},
	primaryClass={cs.CL},
	url={https://arxiv.org/abs/2612.34587},
}
```
