# Soft Metrics: Continuous Relaxations of ChrF, BLEU, and ROUGE

> **Abstract:**
> Evaluation metrics for natural language generation, such as ChrF, BLEU, or ROUGE, operate on discrete text.
> While robust and standing the test of time, they are not differentiable.
> As a result, these metrics cannot be used directly to train models or for gradient-based analysis.
> We introduce soft-ChrF, soft-BLEU, and soft-ROUGE, fully differentiable approximations of their "hard" counterparts.
> The soft metrics operate continuously over token probability distributions rather than discrete strings.
> We formally show that the soft metrics are exactly equivalent to the hard versions in deterministic cases.
> Empirically, we show that soft metrics strongly align with their expected hard counterparts on probabilistic inputs and yield similar gradients at vastly lower compute costs.

First install the package (no need to clone):
```bash
pip install soft-metrics
```

Then you can use the library as:
```python
import soft_metrics
import torch

hyp_str = "The agile brownish foxie."
ref_str = "The quick brown fox."
tmp = soft_metrics.str_to_tensor(hyp_str+ref_str)
hyp_p = tmp[:len(hyp_str)]
ref_p = tmp[len(hyp_str):]

# 0.3652
# choose approx="upper", "lower", or "center"
# default is "center"
soft_metrics.soft_chrf(hyp_p, ref_p)
# 0.3652
soft_metrics.hard_chrf(hyp_str, ref_str)

# add probabilistic noise
hyp_p += torch.rand_like(hyp_p) / 50
hyp_p = hyp_p / hyp_p.sum(dim=1, keepdim=True)
ref_p += torch.rand_like(ref_p) / 50
ref_p = ref_p / ref_p.sum(dim=1, keepdim=True)

# 0.1880
soft_metrics.soft_chrf(hyp_p, ref_p)
# 0.2094
soft_metrics.hard_chrf_expected(hyp_p, ref_p)
```

## Replicating the paper

To replicate the paper you need to clone the repository and then run:

```bash
pip install -e .
python3 scripts/03-points_figure.py
python3 scripts/04-points_toml.py
python3 scripts/05-grads_toml.py
```

which generates experiment results in `computed/`.


Replicating the applications requires more dependencies and more compute.
For the training parameters and data details of each run, see `python3 scripts/12b-toy_example_tiny_mt.py --help` and the appendix of the paper.

```bash
pip install -e ".[dev]"
python3 scripts/12a-toy_example_distribution.py
python3 scripts/12b-toy_example_tiny_mt.py --loss ce --out-dir computed/toy_outputs/12b/ce
python3 scripts/12c-toy_example_attribution.py
python3 scripts/12-tables.py
```

## Bibliography

If you use this work, please cite as:
```bibtex
TODO
```