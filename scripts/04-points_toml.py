import os
import random
import statistics

import scipy.stats
import toml
import torch
import tqdm

os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")

from soft_metrics.compute import (
    hard_bleu_expected,
    hard_chrf_expected,
    hard_rouge_expected,
    soft_bleu,
    soft_chrf,
    soft_rouge,
)
from soft_metrics.compute_others import (
    soft_bleu_casas,
    soft_bleu_lower_zhukov,
    soft_bleu_wang,
)
from soft_metrics.utils import get_data_default, str_to_tensor

data = random.Random(0).sample(get_data_default(), k=10)
random.seed(0)

conditions = [
    ("deterministic", "deterministic"),
    ("probabilistic", "deterministic"),
    ("probabilistic", "probabilistic"),
]

# We will store the results in a dict to be dumped into TOML
results = {}


def get_mae(a, b):
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def mean_and_ci(values):
    n = len(values)
    if n > 1:
        se = scipy.stats.sem(values)
        t_crit = scipy.stats.t.ppf(0.975, n - 1)
        return float(statistics.mean(values)), float(se * t_crit)
    elif n == 1:
        return float(values[0]), 0.0
    return 0.0, 0.0


def compute_correlations(metric_name, hyp_type, ref_type):
    print(
        f"Computing correlations for {metric_name} with hyp_type={hyp_type} and ref_type={ref_type}"
    )

    soft_vals_upper, soft_vals_mean, soft_vals_lower = [], [], []
    other_zhukov, other_casas, other_wang = [], [], []
    hard_vals = []

    corr_item_u, corr_item_m, corr_item_l = [], [], []
    corr_item_z, corr_item_c, corr_item_w = [], [], []

    l1_item_u, l1_item_m, l1_item_l = [], [], []
    l1_item_z, l1_item_c, l1_item_w = [], [], []

    for item in tqdm.tqdm(data):
        soft_item_u, soft_item_m, soft_item_l = [], [], []
        item_z, item_c, item_w = [], [], []
        hard_item_local = []

        for hyp in random.sample(item.hyps, k=10):
            hypref = str_to_tensor(hyp + item.ref)
            hyp_tensor = hypref[: len(hyp)]
            ref_tensor = hypref[len(hyp) :]

            if hyp_type == "probabilistic":
                hyp_tensor = hyp_tensor + torch.rand_like(hyp_tensor) / 100
                hyp_tensor = hyp_tensor / hyp_tensor.sum(dim=1, keepdim=True)
            if ref_type == "probabilistic":
                ref_tensor = ref_tensor + torch.rand_like(ref_tensor) / 100
                ref_tensor = ref_tensor / ref_tensor.sum(dim=1, keepdim=True)

            hard_samples = (
                100 if hyp_type == "probabilistic" or ref_type == "probabilistic" else 1
            )

            if metric_name == "chrf":
                sv_u = soft_chrf(hyp_tensor, ref_tensor, approx="upper").item() * 100
                sv_m = soft_chrf(hyp_tensor, ref_tensor, approx="center").item() * 100
                sv_l = soft_chrf(hyp_tensor, ref_tensor, approx="lower").item() * 100
                hard_val = (
                    hard_chrf_expected(hyp_tensor, ref_tensor, samples=hard_samples)
                    * 100
                )
            elif metric_name == "rouge":
                sv_u = soft_rouge(hyp_tensor, ref_tensor, approx="upper").item() * 100
                sv_m = soft_rouge(hyp_tensor, ref_tensor, approx="center").item() * 100
                sv_l = soft_rouge(hyp_tensor, ref_tensor, approx="lower").item() * 100
                hard_val = (
                    hard_rouge_expected(hyp_tensor, ref_tensor, samples=hard_samples)
                    * 100
                )
            elif metric_name == "bleu":
                sv_u = soft_bleu(hyp_tensor, ref_tensor, approx="upper").item() * 100
                sv_m = soft_bleu(hyp_tensor, ref_tensor, approx="center").item() * 100
                sv_l = soft_bleu(hyp_tensor, ref_tensor, approx="lower").item() * 100
                hard_val = (
                    hard_bleu_expected(hyp_tensor, ref_tensor, samples=hard_samples)
                    * 100
                )

                v_z = soft_bleu_lower_zhukov(hyp_tensor, ref_tensor).item() * 100
                v_c = soft_bleu_casas(hyp_tensor, ref_tensor).item() * 100
                v_w = soft_bleu_wang(hyp_tensor, ref_tensor).item() * 100

                item_z.append(v_z)
                item_c.append(v_c)
                item_w.append(v_w)

                other_zhukov.append(v_z)
                other_casas.append(v_c)
                other_wang.append(v_w)
            else:
                raise ValueError(f"Unknown metric: {metric_name}")

            soft_item_u.append(sv_u)
            soft_item_m.append(sv_m)
            soft_item_l.append(sv_l)
            hard_item_local.append(hard_val)

            soft_vals_upper.append(sv_u)
            soft_vals_mean.append(sv_m)
            soft_vals_lower.append(sv_l)
            hard_vals.append(hard_val)

        corr_item_u.append(scipy.stats.kendalltau(soft_item_u, hard_item_local)[0])
        corr_item_m.append(scipy.stats.kendalltau(soft_item_m, hard_item_local)[0])
        corr_item_l.append(scipy.stats.kendalltau(soft_item_l, hard_item_local)[0])

        l1_item_u.append(get_mae(soft_item_u, hard_item_local))
        l1_item_m.append(get_mae(soft_item_m, hard_item_local))
        l1_item_l.append(get_mae(soft_item_l, hard_item_local))

        if metric_name == "bleu":
            corr_item_z.append(scipy.stats.kendalltau(item_z, hard_item_local)[0])
            corr_item_c.append(scipy.stats.kendalltau(item_c, hard_item_local)[0])
            corr_item_w.append(scipy.stats.kendalltau(item_w, hard_item_local)[0])

            l1_item_z.append(get_mae(item_z, hard_item_local))
            l1_item_c.append(get_mae(item_c, hard_item_local))
            l1_item_w.append(get_mae(item_w, hard_item_local))

    def build_dict(soft_vals, hard_vals, corr_item_list, l1_item_list):
        tau_global = float(scipy.stats.kendalltau(soft_vals, hard_vals)[0])  # type: ignore
        l1_global = get_mae(soft_vals, hard_vals)
        tau_item, tau_item_ci = mean_and_ci(corr_item_list)
        l1_item_val, l1_item_ci = mean_and_ci(l1_item_list)
        return {
            "tau_global": tau_global,
            "tau_item": tau_item,
            "tau_item_ci": tau_item_ci,
            "l1_global": l1_global,
            "l1_item": l1_item_val,
            "l1_item_ci": l1_item_ci,
        }

    out = {
        "soft_upper": build_dict(soft_vals_upper, hard_vals, corr_item_u, l1_item_u),
        "soft_center": build_dict(soft_vals_mean, hard_vals, corr_item_m, l1_item_m),
        "soft_lower": build_dict(soft_vals_lower, hard_vals, corr_item_l, l1_item_l),
    }

    if metric_name == "bleu":
        out["zhukov"] = build_dict(other_zhukov, hard_vals, corr_item_z, l1_item_z)
        out["casas"] = build_dict(other_casas, hard_vals, corr_item_c, l1_item_c)
        out["wang"] = build_dict(other_wang, hard_vals, corr_item_w, l1_item_w)

    return out


for metric in ["chrf", "bleu", "rouge"]:
    results[metric] = {}
    for hyp_type, ref_type in conditions:
        cond_key = f"{hyp_type}_{ref_type}"
        results[metric][cond_key] = compute_correlations(metric, hyp_type, ref_type)

if not os.path.exists("computed"):
    os.makedirs("computed")

with open("computed/data_points.toml", "w") as f:
    toml.dump(results, f)
