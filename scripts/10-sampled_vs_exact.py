from collections import defaultdict
import argparse
from statistics import mean
from time import perf_counter
from typing import Tuple
import torch
import torch.nn.functional as F
import tqdm
from random import shuffle

from soft_metrics.subword_to_char_seqs import (
    efficient_subword_to_char,
    tokens_to_char_dp,
    top_p_sample_sequences,
)
from soft_metrics.utils import plot_probability_sequences, tokenize, seq_to_tensor


def prepare_simple() -> list:
    vocabulary_tokens = {
            "<eos>": 0,
            "a": 1,
            "cat": 2,
            "sat": 3,
            "on": 4,
            "the": 5,
            "mat": 6,
    }


    probabilities = torch.tensor(
        [
            [0.0, 0.6, 0.01, 0.01, 0.01, 0.36, 0.01],
            [0.0, 0.01, 0.95, 0.01, 0.01, 0.01, 0.01],
            [0.0, 0.01, 0.01, 0.95, 0.01, 0.01, 0.01],
            [0.0, 0.01, 0.01, 0.01, 0.95, 0.01, 0.01],
            [0.0, 0.36, 0.01, 0.01, 0.01, 0.6, 0.01],
            [0.0, 0.01, 0.01, 0.01, 0.01, 0.01, 0.95],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )

    return [(probabilities, vocabulary_tokens)]

def build_char_vocab(vocabulary:dict)->Tuple[dict,dict]:
    """Keep token endings explicit, so words like 'zu' and 'zur' are distinct."""
    vocabulary_chars = {"<eos>": 0, "<eot>": 1}
    i = 2
    tok_to_char_vocab_mapping = defaultdict(list)
    char_to_tok_vocab_mapping = defaultdict(list)
    for ke, vals in vocabulary.items():
        if ke == "<eos>":
            continue
        for j, c in enumerate(ke):
            if c not in vocabulary_chars:
                vocabulary_chars[c] = i
                i += 1
            char_to_tok_vocab_mapping[c].append((vals, j))
            tok_to_char_vocab_mapping[vals].append(vocabulary_chars[c])
        tok_to_char_vocab_mapping[vals].append(vocabulary_chars["<eot>"])
    char_to_tok_vocab_mapping["<eos>"].append((0, 0))
    tok_to_char_vocab_mapping[0].append(0)

    return vocabulary_chars, tok_to_char_vocab_mapping

def prepare_wmt(limit=None, seed=0):
    from soft_metrics.utils import get_data_default

    data = get_data_default(min_length=20, max_length=200)

    generator = torch.Generator().manual_seed(seed)

    shuffle(data)

    for item in data[:limit]:

        vocabulary_tokens = {"<eos>": 0}
        ref_str = item.ref

        ref_tokens = tokenize(ref_str)

        vocab = sorted(set(ref_tokens))

        for t in vocab:
            if t not in vocabulary_tokens:
                vocabulary_tokens[t] = len(vocabulary_tokens)
        vocab_size = len(vocabulary_tokens)
        ref_base = seq_to_tensor(ref_tokens, vocabulary_tokens)
        seq_len = ref_base.shape[0]

        logits = ref_base * 2.0 + torch.randn(seq_len, vocab_size, generator=generator)
        logits.requires_grad_(True)
        probs = F.softmax(logits, dim=-1)

        yield probs, vocabulary_tokens


def position_kl(input_t:torch.Tensor, target_t:torch.Tensor, epsilon=1e-8)->torch.Tensor:
    """Mean KL(target || input), including the probability a position is absent.

    Inputs must be unconditional character masses (normalize=False). Symmetric
    smoothing makes the reported KL finite even for an unobserved MC category.
    """
    max_length = max(input_t.shape[0], target_t.shape[0])
    if max_length == 0:
        return input.sum() * 0

    def distribution(values):
        values = F.pad(values, (0, 0, 0, max_length - values.shape[0]))
        absent = (1 - values.sum(-1, keepdim=True)).clamp_min(0)
        values = torch.cat((values, absent), dim=-1) + epsilon
        return values / values.sum(-1, keepdim=True)

    input_prob = distribution(input_t)
    target_prob = distribution(target_t)
    return F.kl_div(target_prob.log(), input_prob, reduction="batchmean")


def position_tv(input_t: torch.Tensor, target_t: torch.Tensor) -> torch.Tensor:
    """Mean positional TV, including the probability a position is absent.

    Inputs share a character vocabulary and contain unconditional character
    masses (normalize=False). Missing positions have zero character mass.
    Two empty sequences have distance zero. No smoothing is applied.
    """
    max_length = max(input_t.shape[0], target_t.shape[0])
    if max_length == 0:
        return (input_t.sum() + target_t.sum()) * 0
    input_t = F.pad(input_t, (0, 0, 0, max_length - input_t.shape[0]))
    target_t = F.pad(target_t, (0, 0, 0, max_length - target_t.shape[0]))
    input_absent = (1 - input_t.sum(dim=-1)).clamp_min(0)
    target_absent = (1 - target_t.sum(dim=-1)).clamp_min(0)
    character_difference = (input_t - target_t).abs().sum(dim=-1)
    absent_difference = (input_absent - target_absent).abs()
    return 0.5 * (character_difference + absent_difference).mean()


def expected_character_match(
    q_exact: torch.Tensor,
    q_stochastic: torch.Tensor,
    normalize: bool = False,
) -> torch.Tensor:
    """
    Args:
        q_exact:      [T_E, C] DP character distributions.
        q_stochastic: [T_S, C] stochastic character distributions.
        normalize:    Average ECM over shared positions.

    Returns:
        Scalar ECM score.
    """
    if q_exact.shape[-1] != q_stochastic.shape[-1]:
        raise ValueError("Character vocabulary sizes must match")

    T = min(q_exact.shape[0], q_stochastic.shape[0])

    if T == 0:
        return q_exact.new_tensor(0.0)

    match = (q_exact[:T] * q_stochastic[:T]).sum(dim=-1)

    return match.mean() if normalize else match.sum()

def top_character_match(
    q_exact: torch.Tensor,
    q_stochastic: torch.Tensor,
    normalize: bool = False,
) -> torch.Tensor:
    """
    Args:
        q_exact:      [T_E, C] DP character distributions.
        q_stochastic: [T_S, C] stochastic character distributions.
        normalize:    Average over shared positions; otherwise return count.

    Returns:
        Scalar top-character agreement score.
    """
    if q_exact.shape[-1] != q_stochastic.shape[-1]:
        raise ValueError("Character vocabulary sizes must match")

    T = min(q_exact.shape[0], q_stochastic.shape[0])

    if T == 0:
        return q_exact.new_tensor(0.0)

    top_exact = q_exact[:T].argmax(dim=-1)
    top_stochastic = q_stochastic[:T].argmax(dim=-1)
    match = (top_exact == top_stochastic).to(dtype=q_exact.dtype)

    return match.mean() if normalize else match.sum()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trials", type=int, default=1)
    args = parser.parse_args()
    
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be nonnegative")

    k_samples_grid = [1,10,100,1000]
    data_splits = []
    for t in range(args.trials):
        data_samples = list(prepare_wmt(limit=args.limit, seed=args.seed))
        data_splits.append(data_samples)


    for k in k_samples_grid:
        dp_times = []
        sampling_times = []
        kl_divs_s = []
        exact_matches_s = []
        top_character_matches_s = []
        tv_distances_s = []
        
        for data_split in data_splits:
            
            generator = torch.Generator().manual_seed(args.seed)

            kl_divs = 0.0
            exact_matches = 0.0
            top_character_matches = 0.0
            tv_distances = 0.0
            n_samples = 0
            sampling_seconds = 0.0
            conversion_seconds = 0.0
            dp_seconds = 0.0

            for data_sample in tqdm.tqdm(data_split):

                probabilities, vocabulary_tokens = data_sample[0], data_sample[1]

                vocabulary_chars, tok_to_char_vocab_mapping = build_char_vocab(vocabulary_tokens)

                token_labels = [
                    token
                    for token, _ in sorted(vocabulary_tokens.items(), key=lambda item: item[1])
                ]
                character_labels = [
                    character
                    for character, _ in sorted(vocabulary_chars.items(), key=lambda item: item[1])
                ]

                # sampling
                sampling_start = perf_counter()
                sampled_lattices = top_p_sample_sequences(
                    probabilities, 1.0, k, eos_token_id=0, generator=generator
                )
                sampling_end = perf_counter()

                res_approx = efficient_subword_to_char(
                    probabilities,
                    sampled_lattices,
                    tok_to_char_vocab_mapping,
                    len(vocabulary_chars),
                    normalize=False,
                )
                conversion_end = perf_counter()
                sampling_seconds += sampling_end - sampling_start
                conversion_seconds += conversion_end - sampling_end


                dp_start = perf_counter()
                # exact
                res_dp = tokens_to_char_dp(
                    probabilities,
                    sampled_lattices,
                    tok_to_char_vocab_mapping,
                    len(vocabulary_chars),
                    normalize=False,
                    eos_token_id=0,
                )
                dp_end = perf_counter()
                dp_seconds += dp_end - dp_start

                kl = position_kl(res_approx, res_dp)
                kl_divs += kl.item()
                exact_matches += expected_character_match(res_dp, res_approx, normalize=True).item()
                top_character_matches += top_character_match(res_dp, res_approx, normalize=True).item()
                tv_distances += position_tv(res_approx, res_dp).item()
                n_samples+=1

                # plot_probability_sequences(
                #     probabilities=[probabilities, res_approx, res_exact],
                #     labels=[token_labels, character_labels, character_labels],
                #     titles=[
                #         "Token Probability",
                #         "Approx Char Probability",
                #         "Exact Char Probability",
                #     ],
                # )
            #if n_samples:
                # print("Mean KL(DP||sampled): ", kl_divs / n_samples)
                kl_divs_s.append(kl_divs / n_samples)
            #    print("Mean normalized exact match: ", exact_matches / n_samples)
                exact_matches_s.append(exact_matches / n_samples)
            #    print("Mean expected exact character match (ECM): ", expected_exact_character_matches / n_samples)
                top_character_matches_s.append(top_character_matches / n_samples)
            #    print("Mean total variation distance: ", tv_distances / n_samples)
                tv_distances_s.append(tv_distances / n_samples)
            if not n_samples:
                print("No data points processed.")
            # print(f"Performance over {n_samples} data points (CPU wall time):")
            # for label, seconds in (
            #     ("Path sampling", sampling_seconds),
            #     ("Approximate character conversion", conversion_seconds),
            #     ("Total sampling pipeline", sampling_seconds + conversion_seconds),
            #     ("DP", dp_seconds)
            # ):
            #     average_ms = 1000 * seconds / n_samples if n_samples else 0.0
            #     print(f"  {label}: {seconds:.3f} s total, {average_ms:.3f} ms/data point")

            dp_times.append(dp_seconds)
            sampling_times.append(sampling_seconds + conversion_seconds)
        
        print(f"+++ Average over {args.trials} trials +++")
        print(f"  DP : {mean(dp_times):.3f}")
        print(f"  SAMPLING with {k} samples: {mean(sampling_times):.3f}")
        print(f"KL : {mean(kl_divs_s)} ")
        if exact_matches_s:
            print(f"Normalized exact match: {mean(exact_matches_s)}")
        if top_character_matches_s:
            print(f"Top charatcer matches: {mean(top_character_matches_s)}")
        if tv_distances_s:
            print(f"Total variation distance: {mean(tv_distances_s)}")

