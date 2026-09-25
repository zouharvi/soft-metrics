import os
import sys
import torch
import scipy.stats
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/..")
from soft_metrics.compute import (
    hard_chrf, soft_chrf,
    hard_bleu, soft_bleu,
    hard_rouge, soft_rouge
)
from soft_metrics.utils import tokenize

# --- CONFIGURATION ---
METRICS = ["chrf", "bleu", "rouge"]

# TODO: more examples
hyp_str = "the dog runs fast"
ref_str = "the doggie runs fast"
K_reinforce = 50000
# ---------------------

results_dict = {}

for METRIC in METRICS:
    print(f"Evaluating gradients for {METRIC.upper()} metric...")
    
    # Prepare tokenization and vocabulary
    if METRIC == "chrf":
        hyp_tokens = list(hyp_str)
        ref_tokens = list(ref_str)
        hard_fn = lambda h, r: hard_chrf(h, r, clipped=True)
        soft_fn = lambda h_prob, r_prob: soft_chrf(h_prob, r_prob, clipped=True)
        join_str = ""
    else:
        hyp_tokens = tokenize(hyp_str)
        ref_tokens = tokenize(ref_str)
        if METRIC == "bleu":
            hard_fn = lambda h, r: hard_bleu(h, r, clipped=True)
            soft_fn = lambda h_prob, r_prob: soft_bleu(h_prob, r_prob, clipped=True)
        else:
            hard_fn = lambda h, r: hard_rouge(h, r, clipped=True)
            soft_fn = lambda h_prob, r_prob: soft_rouge(h_prob, r_prob, clipped=True)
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
    torch.manual_seed(42)
    logits = hyp_base * 2.0 + torch.randn(seq_len, vocab_size)
    logits.requires_grad_(True)
    probs = F.softmax(logits, dim=-1)

    # =====================================================================
    # 1. Analytical Soft Gradient
    # =====================================================================
    soft_score = soft_fn(probs, ref_tensor)
    soft_score.backward()
    assert logits.grad is not None
    grad_soft = logits.grad.clone()
    logits.grad.zero_()

    # Helper to decode sample indices back to string format for hard metric
    def decode_sample(indices):
        return join_str.join([vocab[idx.item()] for idx in indices])

    # =====================================================================
    # 2. REINFORCE Gradient Estimator on Hard Metric
    # =====================================================================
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

    # =====================================================================
    # 3. Evaluation and Comparison
    # =====================================================================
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
        avg_tau = sum(taus) / len(taus) if taus else 0.0
        
        return {"cos_sim": cos_sim, "l2_diff": l2_diff, "avg_tau": avg_tau}

    eval_soft = evaluate_grads(grad_soft, grad_reinforce_1)
    eval_noise = evaluate_grads(grad_reinforce_1, grad_reinforce_2)
    
    results_dict[METRIC] = {
        "soft_vs_reinforce": eval_soft,
        "reinforce_vs_reinforce": eval_noise
    }

# Write results to computed/data_grad.toml
out_dir = "computed"
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

toml_path = os.path.join(out_dir, "data_grad.toml")
with open(toml_path, "w") as f:
    for metric, data in results_dict.items():
        f.write(f"[{metric}]\n")
        f.write(f"soft_cos = {data['soft_vs_reinforce']['cos_sim']:.4f}\n")
        f.write(f"soft_tau = {data['soft_vs_reinforce']['avg_tau']:.4f}\n")
        f.write(f"soft_l2 = {data['soft_vs_reinforce']['l2_diff']:.4f}\n")
        f.write(f"noise_cos = {data['reinforce_vs_reinforce']['cos_sim']:.4f}\n")
        f.write(f"noise_tau = {data['reinforce_vs_reinforce']['avg_tau']:.4f}\n")
        f.write(f"noise_l2 = {data['reinforce_vs_reinforce']['l2_diff']:.4f}\n\n")

print(f"Results successfully written to {toml_path}")
