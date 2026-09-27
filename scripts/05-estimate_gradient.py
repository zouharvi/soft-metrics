# ruff: noqa: B023
import os
import random
import statistics
import sys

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
from soft_metrics.utils import get_data_raw, tokenize

data = get_data_raw()
data = [x for x in data if len(x.ref.split()) >= 10]
random.seed(0)
data = random.sample(data, k=10)

METRICS = ["chrf", "bleu", "rouge"]
K_reinforce = 50_000

results_dict = {}

for METRIC in METRICS:
    print(f"Evaluating gradients for {METRIC.upper()} metric...")

    eval_soft_list = []
    eval_noise_list = []

    for item in tqdm.tqdm(data):
        hyp_str = random.choice(item.hyps)
        ref_str = item.ref

        # Prepare tokenization and vocabulary
        if METRIC == "chrf":
            hyp_tokens = list(hyp_str)
            ref_tokens = list(ref_str)
            hard_fn = lambda h, r: hard_chrf(h, r)
            soft_fn = lambda h_prob, r_prob: soft_chrf(h_prob, r_prob)
            join_str = ""
        else:
            hyp_tokens = tokenize(hyp_str)
            ref_tokens = tokenize(ref_str)
            if METRIC == "bleu":
                hard_fn = lambda h, r: hard_bleu(h, r)
                soft_fn = lambda h_prob, r_prob: soft_bleu(h_prob, r_prob)
            elif METRIC == "rouge":
                hard_fn = lambda h, r: hard_rouge(h, r)
                soft_fn = lambda h_prob, r_prob: soft_rouge(h_prob, r_prob)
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

        # Simulate a model's predicted logits around the ground truth
        torch.manual_seed(0)
        logits = hyp_base * 2.0 + torch.randn(seq_len, vocab_size)
        logits.requires_grad_(True)
        probs = F.softmax(logits, dim=-1)

        # gradient via our soft metrics
        soft_score = soft_fn(probs, ref_tensor)
        soft_score.backward()
        assert logits.grad is not None
        grad_soft = logits.grad.clone()
        logits.grad.zero_()

        def decode_sample(indices):
            return join_str.join([vocab[idx.item()] for idx in indices])

        # REINFORCE gradient
        def get_reinforce_grad(K):
            with torch.no_grad():
                probs_det = probs.detach()
                samples = torch.multinomial(probs_det, K, replacement=True).T
                
                rewards = torch.tensor([hard_fn(decode_sample(samples[i]), ref_str) for i in range(K)])
                baseline = rewards.mean()
                
                samples_one_hot = F.one_hot(samples, num_classes=vocab_size).float()
                grad = ((rewards - baseline).view(K, 1, 1) * (samples_one_hot - probs_det)).mean(dim=0)
            return grad

        grad_reinforce_1 = get_reinforce_grad(K_reinforce)
        grad_reinforce_2 = get_reinforce_grad(K_reinforce)

        # evaluate things
        def evaluate_grads(g1, g2):
            g1_flat, g2_flat = g1.flatten(), g2.flatten()
            
            cos_sim = F.cosine_similarity(g1_flat.unsqueeze(0), g2_flat.unsqueeze(0)).item()
            l2_diff = torch.norm(g1_flat - g2_flat).item()
            
            taus = []
            for t in range(seq_len):
                if g1[t].std() > 1e-8 and g2[t].std() > 1e-8:
                    corr, _ = scipy.stats.kendalltau(g1[t].cpu().numpy(), g2[t].cpu().numpy())
                    if not torch.isnan(torch.tensor(corr)):
                        taus.append(corr)
            avg_tau = statistics.mean(taus) if taus else 0.0
            
            return {"cos": cos_sim, "l2": l2_diff, "tau": float(avg_tau)}

        eval_soft_list.append(evaluate_grads(grad_soft, grad_reinforce_1))
        eval_soft_list.append(evaluate_grads(grad_soft, grad_reinforce_2))
        eval_noise_list.append(evaluate_grads(grad_reinforce_1, grad_reinforce_2))

    def avg_dicts(dicts):
        return {k: statistics.mean(d[k] for d in dicts) for k in dicts[0]}

    results_dict[METRIC] = {
        "soft": avg_dicts(eval_soft_list),
        "reinforce": avg_dicts(eval_noise_list)
    }

if not os.path.exists("computed"):
    os.makedirs("computed")

with open("computed/data_grad.toml", "w") as f:
    toml.dump(results_dict, f)
