"""
Strategies for going from sequences of subword probabilities from model output to sequences of character probabilities.
"""
from collections import defaultdict
from collections.abc import Mapping, Sequence
from utils import plot_probability_sequences

import torch

def naive_subword_to_char(
    probabilities: torch.Tensor,
    sampled_paths: list[torch.Tensor],
    token_to_char_ids: Mapping[int, Sequence[int]] | Sequence[Sequence[int]],
    character_vocab_size: int,
    normalize: bool = True,
) -> torch.Tensor:
    """Compute character probabilities over all token sequences using DP.

    ``sampled_paths`` is unused, but kept for compatibility with tok_to_char.
    EOS comes from the token mapping. ``normalize`` normalizes nonzero rows.
    """
    if probabilities.ndim != 2:
        raise ValueError("probabilities must have shape (L, vocabulary_size)")
    if not torch.is_floating_point(probabilities):
        raise TypeError("probabilities must be a floating-point tensor")
    if isinstance(character_vocab_size, bool) or character_vocab_size < 1:
        raise ValueError("character_vocab_size must be a positive integer")
    try:
        tokens = [tuple(token_to_char_ids[i]) for i in range(probabilities.shape[1])]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("token_to_char_ids must define every token ID") from error
    if any(c < 0 or c >= character_vocab_size for token in tokens for c in token):
        raise ValueError("token_to_char_ids contains a character outside the vocabulary")

    max_token_len = max(map(len, tokens), default=0)
    max_len = probabilities.shape[0] * max_token_len

    dp = probabilities.new_zeros(max_len + 1)
    dp[0] = 1.0

    char_probs = probabilities.new_zeros((max_len, character_vocab_size))

    for step_idx, step in enumerate(probabilities):
        new_dp = torch.zeros_like(dp)
        # All possible start positions after the preceding token steps.
        num_starts = step_idx * max_token_len + 1
        for token_id, token in enumerate(tokens):
            mass = dp[:num_starts] * step[token_id]
            for offset, char_id in enumerate(token):
                char_probs[offset:offset + num_starts, char_id] += mass
            new_dp[len(token):len(token) + num_starts] += mass

        dp = new_dp

    if normalize:
        row_mass = char_probs.sum(dim=1, keepdim=True)
        char_probs = char_probs / torch.where(row_mass > 0, row_mass, 1)

    return char_probs

def efficient_subword_to_char(steps, char2id):
    "Efficient implemention: above can be improved"
    raise NotImplementedError("Todo")

def main():
    if __package__:
        from .tok_to_char import top_p_sample_sequences
    else:
        from tok_to_char import top_p_sample_sequences

    vocabulary_tokens = {"<eos>":0,"a":1, "cat":2,"sat":3,"on":4,"the":5,"mat":6}
    vocabulary_chars = {"<eos>":0}
    i=1
    tok_to_char_vocab_mapping = defaultdict(list)
    char_to_tok_vocab_mapping = defaultdict(list)
    for ke,vals in vocabulary_tokens.items():
        if ke == "<eos>":
            continue
        for j,c in enumerate(ke):
            if c not in vocabulary_chars:
                vocabulary_chars[c]=i
                i+=1
            char_to_tok_vocab_mapping[c].append((vals,j))
            tok_to_char_vocab_mapping[vals].append(vocabulary_chars[c])
    char_to_tok_vocab_mapping["<eos>"].append((0,0))
    tok_to_char_vocab_mapping[0].append(0)
    print(vocabulary_tokens,  vocabulary_chars, char_to_tok_vocab_mapping, tok_to_char_vocab_mapping)
    probabilities = torch.tensor([
                     [0.0,0.6,0.01,0.01,0.01,0.36,0.01],
                     [0.0,0.01,0.95,0.01,0.01,0.01,0.01],
                     [0.0,0.01,0.01,0.95,0.01,0.01,0.01],
                     [0.0,0.01,0.01,0.01,0.95,0.01,0.01],
                     [0.0,0.36,0.01,0.01,0.01,0.6,0.01],
                     [0.0,0.01,0.01,0.01,0.01,0.01,0.95],
                     [1.0,0.0,0.0,0.0,0.0,0.0,0.0]
                     ])
    print(probabilities)

    sampled_lattices = top_p_sample_sequences(probabilities,0.9,100,eos_token_id=0)

    res = naive_subword_to_char(
        probabilities,
        sampled_lattices,
        tok_to_char_vocab_mapping,
        len(vocabulary_chars),
    )
    print(res.shape)
    token_labels = [token for token, _ in sorted(vocabulary_tokens.items(), key=lambda item: item[1])]
    character_labels = [
        character for character, _ in sorted(vocabulary_chars.items(), key=lambda item: item[1])
    ]
    plot_probability_sequences(
        [probabilities,res],
        labels=[token_labels,character_labels],
        titles=["Token Probabilities","Character Probabilities"]
    )


if __name__ == "__main__":
    main()
