# ruff: noqa: B023
import os
import random
import statistics
import sys
import time

import scipy.stats
import toml
import torch
import torch.nn.functional as F
import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/..")
from soft_metrics.compute import (
    hard_bleu,
    hard_chrf,
    hard_rouge,
    soft_bleu,
    soft_chrf,
    soft_rouge,
)
from soft_metrics.compute_others import (
    soft_bleu_casas,
    soft_bleu_lower_zhukov,
    soft_bleu_wang,
)
from soft_metrics.utils import get_data_raw, tokenize

data = get_data_raw()
data = [
    x
    for x in data
    if len(x.ref.split()) >= 10 and len(x.ref.split()) < 50 and len(x.hyps) >= 10
]
random.seed(0)
data = random.sample(data, k=100)

METRICS = ["chrf", "bleu", "rouge"]
SAMPLE_COUNTS = [1, 100, 1_000, 10_000]
FD_COUNTS = [1]
MASTER_K = 100_000

# Results structure: results_lists[method][metric] = list of {cos, tau, l2, time}
methods = (
    [f"reinforce_{k}" for k in SAMPLE_COUNTS]
    + [f"fd_{k}" for k in FD_COUNTS]
    + ["soft_upper", "soft_center", "soft_lower", "zhukov", "casas", "wang"]
)
results_lists = {method: {m: [] for m in METRICS} for method in methods}

for METRIC in METRICS:
    print(f"Evaluating compute scaling for {METRIC.upper()} metric...")

    for item in tqdm.tqdm(data):
        hyp_str = random.choice(item.hyps)
        ref_str = item.ref

        if METRIC == "chrf":
            hyp_tokens = list(hyp_str)
            ref_tokens = list(ref_str)
            hard_fn = lambda h, r: hard_chrf(h, r, clipped=True)
            soft_fn_upper = lambda h_prob, r_prob: soft_chrf(
                h_prob, r_prob, clipped=True, approx="upper"
            )
            soft_fn_center = lambda h_prob, r_prob: soft_chrf(
                h_prob, r_prob, clipped=True, approx="center"
            )
            soft_fn_lower = lambda h_prob, r_prob: soft_chrf(
                h_prob, r_prob, clipped=True, approx="lower"
            )
            join_str = ""
        else:
            hyp_tokens = tokenize(hyp_str)
            ref_tokens = tokenize(ref_str)
            if METRIC == "bleu":
                hard_fn = lambda h, r: hard_bleu(h, r, clipped=True)
                soft_fn_upper = lambda h_prob, r_prob: soft_bleu(
                    h_prob, r_prob, clipped=True, approx="upper"
                )
                soft_fn_center = lambda h_prob, r_prob: soft_bleu(
                    h_prob, r_prob, clipped=True, approx="center"
                )
                soft_fn_lower = lambda h_prob, r_prob: soft_bleu(
                    h_prob, r_prob, clipped=True, approx="lower"
                )
            elif METRIC == "rouge":
                hard_fn = lambda h, r: hard_rouge(h, r, clipped=True)
                soft_fn_upper = lambda h_prob, r_prob: soft_rouge(
                    h_prob, r_prob, clipped=True, approx="upper"
                )
                soft_fn_center = lambda h_prob, r_prob: soft_rouge(
                    h_prob, r_prob, clipped=True, approx="center"
                )
                soft_fn_lower = lambda h_prob, r_prob: soft_rouge(
                    h_prob, r_prob, clipped=True, approx="lower"
                )
            else:
                raise ValueError(f"Unsupported metric: {METRIC}")
            join_str = " "

        vocab = list(set(hyp_tokens + ref_tokens))
        vocab_size = len(vocab)
        vocab_to_i = {v: i for i, v in enumerate(vocab)}

        def seq_to_tensor(seq):
            t = torch.zeros(len(seq), vocab_size)
            for i, tok in enumerate(seq):
                t[i, vocab_to_i[tok]] = 1.0
            return t

        hyp_base = seq_to_tensor(hyp_tokens)
        ref_tensor = seq_to_tensor(ref_tokens)
        seq_len = hyp_base.shape[0]

        torch.manual_seed(0)
        logits = hyp_base * 2.0 + torch.randn(seq_len, vocab_size)
        logits.requires_grad_(True)
        probs = F.softmax(logits, dim=-1)

        def decode_sample(indices):
            return join_str.join([vocab[idx.item()] for idx in indices])

        def get_reinforce_grad(K):
            with torch.no_grad():
                probs_det = probs.detach()
                samples = torch.multinomial(probs_det, K, replacement=True).T

                rewards = torch.tensor(
                    [hard_fn(decode_sample(samples[i]), ref_str) for i in range(K)]
                )
                baseline = rewards.mean()

                samples_one_hot = F.one_hot(samples, num_classes=vocab_size).float()
                grad = (
                    (rewards - baseline).view(K, 1, 1) * (samples_one_hot - probs_det)
                ).mean(dim=0)
            return grad

        def evaluate_grads(g1, g2):
            g1_flat, g2_flat = g1.flatten(), g2.flatten()

            cos_sim = F.cosine_similarity(
                g1_flat.unsqueeze(0), g2_flat.unsqueeze(0)
            ).item()
            l2_diff = torch.norm(g1_flat - g2_flat).item()

            taus = []
            for t in range(seq_len):
                if g1[t].std() > 1e-8 and g2[t].std() > 1e-8:
                    corr, _ = scipy.stats.kendalltau(
                        g1[t].cpu().numpy(), g2[t].cpu().numpy()
                    )
                    if not torch.isnan(torch.tensor(corr)):
                        taus.append(corr)
            avg_tau = statistics.mean(taus) if taus else 0.0

            return {"cos": cos_sim, "l2": l2_diff, "tau": float(avg_tau)}

        # 1. Establish Master Gradient (used as ground truth)
        grad_master = get_reinforce_grad(MASTER_K)

        # 2. Analytical Soft Gradient Evaluation
        def compute_soft(method_name, soft_fn):
            start_t = time.perf_counter()
            soft_score = soft_fn(probs, ref_tensor)
            soft_score.backward(retain_graph=True)
            assert logits.grad is not None
            grad_soft = logits.grad.clone()
            logits.grad.zero_()
            soft_time = time.perf_counter() - start_t

            eval_soft = evaluate_grads(grad_master, grad_soft)
            eval_soft["time"] = soft_time
            results_lists[method_name][METRIC].append(eval_soft)

        compute_soft("soft_upper", soft_fn_upper)
        compute_soft("soft_center", soft_fn_center)
        compute_soft("soft_lower", soft_fn_lower)
        if METRIC == "bleu":
            compute_soft("zhukov", soft_bleu_lower_zhukov)
            compute_soft("casas", soft_bleu_casas)
            compute_soft("wang", soft_bleu_wang)

        # 3. REINFORCE Gradients Evaluation at different sample counts
        for k in SAMPLE_COUNTS:
            start_t = time.perf_counter()
            grad_k = get_reinforce_grad(k)
            k_time = time.perf_counter() - start_t

            eval_k = evaluate_grads(grad_master, grad_k)
            eval_k["time"] = k_time
            results_lists[f"reinforce_{k}"][METRIC].append(eval_k)

        # 4. FD Gradients Evaluation
        def get_fd_grad(K):
            epsilon = 10
            grad_fd = torch.zeros_like(logits)
            with torch.no_grad():
                for t in range(seq_len):
                    for v in range(vocab_size):
                        logits_plus = logits.detach().clone()
                        logits_plus[t, v] += epsilon
                        samples_plus = torch.multinomial(
                            F.softmax(logits_plus, dim=-1), K, replacement=True
                        ).T
                        r_plus = (
                            sum(
                                hard_fn(decode_sample(s), ref_str) for s in samples_plus
                            )
                            / K
                        )

                        logits_minus = logits.detach().clone()
                        logits_minus[t, v] -= epsilon
                        samples_minus = torch.multinomial(
                            F.softmax(logits_minus, dim=-1), K, replacement=True
                        ).T
                        r_minus = (
                            sum(
                                hard_fn(decode_sample(s), ref_str)
                                for s in samples_minus
                            )
                            / K
                        )

                        grad_fd[t, v] = (r_plus - r_minus) / (2 * epsilon)
            return grad_fd

        for k in FD_COUNTS:
            start_t = time.perf_counter()
            grad_k = get_fd_grad(k)
            k_time = time.perf_counter() - start_t

            eval_k = evaluate_grads(grad_master, grad_k)
            eval_k["time"] = k_time
            results_lists[f"fd_{k}"][METRIC].append(eval_k)


# Aggregate and Average (with Confidence Intervals)
def avg_dicts(dicts):
    if not dicts:
        return {}
    res = {}
    n = len(dicts)
    for k in dicts[0]:
        values = [d[k] for d in dicts]
        total = sum(values)

        # Mean or Sum
        res[k] = total if k == "time" else total / n

        # 95% Confidence Interval Delta (using Student's t-distribution)
        if n > 1:
            se = scipy.stats.sem(values)
            # t-distribution critical value for 95% CI
            t_crit = scipy.stats.t.ppf(0.975, n - 1)
            ci_delta = float(se * t_crit)

            # If the metric is summed, scale the standard error CI by N
            if k == "time":
                ci_delta *= n

            res[f"{k}_ci"] = ci_delta
        else:
            res[f"{k}_ci"] = 0.0

    return res


final_results = {}
for method in methods:
    final_results[method] = {}
    for metric in METRICS:
        if results_lists[method][metric]:
            final_results[method][metric] = avg_dicts(results_lists[method][metric])
    if not final_results[method]:
        del final_results[method]

out_dir = "computed"
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

toml_path = os.path.join(out_dir, "data_grad.toml")
with open(toml_path, "w") as f:
    toml.dump(final_results, f)

print(f"Computed scaling results written to {toml_path}")
