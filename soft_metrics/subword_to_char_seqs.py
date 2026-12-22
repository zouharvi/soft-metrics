"""
Strategies for going from sequences of subword probabilities from model output to sequences of character probabilities.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence

import torch

from soft_metrics.utils import plot_probability_sequences


class ZeroMassError(ValueError):
    pass


def naive_subword_to_char(
    probabilities: torch.Tensor,
    sampled_paths: list[torch.Tensor],
    token_to_char_ids: Mapping[int, Sequence[int]] | Sequence[Sequence[int]],
    character_vocab_size: int,
    normalize: bool = True,
    skip_zero: bool = False,
    max_length: int | None = None,
    eos_token_id: int | None = None,
) -> torch.Tensor:
    """Compute character probabilities over all token sequences using DP.

    ``sampled_paths`` is unused, but kept for compatibility with tok_to_char.
    When ``eos_token_id`` is supplied, its characters are emitted and that path
    stops. ``normalize=False`` retains position-existence probabilities.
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
        raise ValueError(
            "token_to_char_ids contains a character outside the vocabulary"
        )

    max_token_len = max(map(len, tokens), default=0)
    max_len = probabilities.shape[0] * max_token_len

    dp = probabilities.new_zeros(max_len + 1)
    dp[0] = 1.0

    char_probs = probabilities.new_zeros((max_len, character_vocab_size))

    for step_idx, step in enumerate(probabilities):
        new_dp = torch.zeros_like(dp)
        # All possible start positions after the preceding token steps.
        num_starts = step_idx * max_token_len + 1
        token_ids = (
            step.nonzero().flatten().tolist() if skip_zero else range(len(tokens))
        )
        for token_id in token_ids:
            token = tokens[token_id]
            mass = dp[:num_starts] * step[token_id]
            for offset, char_id in enumerate(token):
                char_probs[offset : offset + num_starts, char_id] += mass
            if token_id != eos_token_id:
                new_dp[len(token) : len(token) + num_starts] += mass

        dp = new_dp

    char_probs = char_probs[:max_length]
    if normalize:
        row_mass = char_probs.sum(dim=1, keepdim=True)
        char_probs = char_probs / torch.where(row_mass > 0, row_mass, 1)

    return char_probs


def _top_p_distribution(
    distribution: torch.Tensor, p: float
) -> tuple[torch.Tensor, torch.Tensor]:
    if p == 1.0:
        token_ids = torch.nonzero(distribution > 0, as_tuple=True)[0]
        weights = distribution[token_ids]
        return token_ids, weights / weights.sum()
    sorted_probs, sorted_ids = torch.sort(distribution, descending=True)
    cumulative_probs = torch.cumsum(sorted_probs, dim=0)
    keep = (cumulative_probs - sorted_probs < p) & (sorted_probs > 0)
    nucleus_probs = sorted_probs[keep]
    return sorted_ids[keep], nucleus_probs / nucleus_probs.sum()


def top_p_sample_sequences(
    probabilities: torch.Tensor,
    p: float,
    k: int,
    eos_token_id: int | None = None,
    generator: torch.Generator | None = None,
    L: int | None = None,
) -> list[torch.Tensor]:
    """Independently sample ``k`` paths from position-wise distributions.

    At each of the ``L`` positions, every active path independently samples one
    token from that position's top-p nucleus. A sampled EOS token is included in
    its path and stops only that path. The result always contains exactly ``k``
    paths, each with length at most ``L``.
    """
    if L is None:
        L = probabilities.shape[0]
    if L < 0:
        raise ValueError("L must be nonnegative")

    paths: list[list[torch.Tensor]] = [[] for _ in range(k)]
    active_paths = list(range(k))

    for distribution in probabilities[:L]:
        if not active_paths:
            break

        token_ids, nucleus_probs = _top_p_distribution(distribution, p)
        sampled_indices = torch.multinomial(
            nucleus_probs,
            num_samples=len(active_paths),
            replacement=True,
            generator=generator,
        )
        sampled_ids = token_ids.gather(0, sampled_indices)

        still_active: list[int] = []
        for path_index, sampled_id in zip(active_paths, sampled_ids):
            paths[path_index].append(sampled_id)
            if eos_token_id is None or sampled_id.item() != eos_token_id:
                still_active.append(path_index)
        active_paths = still_active

    return [
        torch.stack(path).to(dtype=torch.long)
        if path
        else torch.empty(0, dtype=torch.long, device=probabilities.device)
        for path in paths
    ]


def build_prefix_index(
    token_characters: Sequence[Sequence[int]], character_vocab_size: int
) -> dict[tuple[int, ...], tuple[list[int], list[int]]]:
    prefix_members = {}
    for token_id, characters in enumerate(token_characters):
        characters = tuple(characters)
        for offset, character in enumerate(characters):
            # Characters outside the output vocabulary were ignored by the
            # original per-character scan.
            if 0 <= character < character_vocab_size:
                members, next_characters = prefix_members.setdefault(
                    characters[:offset], ([], [])
                )
                members.append(token_id)
                next_characters.append(character)
    return prefix_members


def token_to_char_probs(
    probabilities: torch.Tensor,
    sampled_paths: list[torch.Tensor],
    token_to_char_ids: Mapping[int, Sequence[int]] | Sequence[Sequence[int]],
    character_vocab_size: int,
    check: bool = True,
) -> list[torch.Tensor]:
    """Convert token distributions into character distributions per path.

    A sampled token supplies the character-prefix history used to align the
    vocabulary at that token position. For each next character, probabilities
    of all vocabulary tokens beginning with ``history + character`` are gathered
    and summed. The row is normalized over characters compatible with the
    current history. Character rows from consecutive sampled tokens are then
    concatenated, producing one variable-length character lattice per path.
    Prefix membership is indexed once, and rows shared by paths at the same
    token position are computed once while retaining their autograd graph.
    Token character sequences must be unique and prefix-free. Include an
    explicit end-of-token character in the mapping when tokens share prefixes.
    """
    if probabilities.ndim != 2:
        raise ValueError("probabilities must have shape (L, vocabulary_size)")

    vocabulary_size = probabilities.shape[1]
    try:
        token_characters = [
            tuple(token_to_char_ids[token_id]) for token_id in range(vocabulary_size)
        ]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("token_to_char_ids must define every token ID") from error

    if not sampled_paths:
        return []

    prefix_members = build_prefix_index(token_characters, character_vocab_size)

    if any(characters in prefix_members for characters in token_characters):
        raise ValueError(
            "token character sequences must be prefix-free; add an explicit "
            "end-of-token character to the mapping"
        )

    prefix_indices: dict[tuple[int, ...], tuple[torch.Tensor, torch.Tensor]] = {}
    row_cache: dict[tuple[int, tuple[int, ...]], torch.Tensor] = {}
    masses: list[torch.Tensor] = []
    probability_checks: list[torch.Tensor] = []
    results: list[torch.Tensor] = []
    for path in sampled_paths:
        if path.ndim != 1 or path.dtype != torch.long:
            raise ValueError("every sampled path must be a one-dimensional long tensor")

        character_rows: list[torch.Tensor] = []
        observed_characters: list[int] = []
        for position, sampled_token in enumerate(path.tolist()):
            history: tuple[int, ...] = ()
            for observed_character in token_characters[sampled_token]:
                key = (position, history)
                if key not in row_cache:
                    if history not in prefix_indices:
                        members, next_characters = prefix_members.get(history, ([], []))
                        prefix_indices[history] = (
                            torch.tensor(
                                members, dtype=torch.long, device=probabilities.device
                            ),
                            torch.tensor(
                                next_characters,
                                dtype=torch.long,
                                device=probabilities.device,
                            ),
                        )
                    indices, character_ids = prefix_indices[history]
                    character_distribution = probabilities.new_zeros(
                        character_vocab_size
                    ).scatter_add(
                        0,
                        character_ids,
                        probabilities[position].index_select(0, indices),
                    )
                    mass = character_distribution.sum()
                    masses.append(mass.detach())
                    row_cache[key] = character_distribution / mass
                character_rows.append(row_cache[key])
                observed_characters.append(observed_character)
                history += (observed_character,)

        lattice = (
            torch.stack(character_rows)
            if character_rows
            else probabilities.new_zeros((0, character_vocab_size))
        )
        # sanity check: tokens sequence probability of the current path matches it corresponding character sequence probability
        if check:
            with torch.no_grad():
                character_indices = torch.tensor(
                    observed_characters, dtype=torch.long, device=probabilities.device
                ).unsqueeze(1)
                character_log_probability = (
                    lattice.gather(1, character_indices).double().log().sum()
                )
                token_log_probability = (
                    probabilities[: path.shape[0]]
                    .gather(1, path.to(device=probabilities.device).unsqueeze(1))
                    .double()
                    .log()
                    .sum()
                )

                probability_checks.append(
                    torch.isclose(
                        character_log_probability,
                        token_log_probability,
                        rtol=1e-5,
                        atol=1e-6,
                    )
                )
        results.append(lattice)

    if masses and (torch.stack(masses) <= 0).any().item():
        raise ZeroMassError(
            "sampled token prefix has zero mass in its token distribution"
        )
    if (
        check
        and probability_checks
        and not torch.stack(probability_checks).all().item()
    ):
        raise AssertionError(
            "character sequence probability does not match token sequence probability"
        )
    return results


def path_tables(
    token_to_char_ids: Sequence[Sequence[int]],
    character_vocab_size: int,
    device: torch.device | str | None = None,
) -> dict:
    token_characters = [tuple(characters) for characters in token_to_char_ids]
    prefix_members = build_prefix_index(token_characters, character_vocab_size)
    prefixes = [(), *sorted(p for p in prefix_members if p)]
    width = max((len(prefix_members[p][0]) for p in prefixes[1:]), default=1)
    first = torch.zeros(len(token_characters), character_vocab_size, device=device)
    members, next_characters = prefix_members.get((), ([], []))
    first[members, next_characters] = 1.0
    member_table = torch.zeros(len(prefixes), width, dtype=torch.long, device=device)
    next_table = torch.zeros(len(prefixes), width, dtype=torch.long, device=device)
    mask_table = torch.zeros(len(prefixes), width, device=device)
    for i, prefix in enumerate(prefixes[1:], start=1):
        members, next_characters = prefix_members[prefix]
        member_table[i, : len(members)] = torch.tensor(members)
        next_table[i, : len(members)] = torch.tensor(next_characters)
        mask_table[i, : len(members)] = 1.0
    return {
        "token_characters": token_characters,
        "prefix_ids": {prefix: i for i, prefix in enumerate(prefixes)},
        "first": first,
        "members": member_table,
        "next": next_table,
        "mask": mask_table,
    }


def path_positions(path: Sequence[int], tables: dict) -> tuple[list[int], list[int]]:
    positions, prefixes = [], []
    for position, token in enumerate(path):
        characters = tables["token_characters"][token]
        for offset in range(len(characters)):
            positions.append(position)
            prefixes.append(tables["prefix_ids"][characters[:offset]])
    return positions, prefixes


def path_char_probs(
    probabilities: torch.Tensor,
    positions: torch.Tensor,
    prefixes: torch.Tensor,
    tables: dict,
    eps: float = 1e-12,
) -> torch.Tensor:
    first = (probabilities @ tables["first"])[positions]
    deep = torch.zeros_like(first).scatter_add(
        1,
        tables["next"][prefixes],
        probabilities[positions[:, None], tables["members"][prefixes]]
        * tables["mask"][prefixes],
    )
    distribution = torch.where((prefixes == 0)[:, None], first, deep)
    return distribution / (distribution.sum(-1, keepdim=True) + eps)


def efficient_subword_to_char(
    probabilities: torch.Tensor,
    sampled_paths: list[torch.Tensor],
    token_to_char_ids: Mapping[int, Sequence[int]] | Sequence[Sequence[int]],
    character_vocab_size: int,
    normalize: bool = True,
) -> torch.Tensor:
    """Approximate one character sequence using only sampled token lattices.

    Each sampled token path is first converted to an aligned character lattice
    by :func:`token_to_char_probs`. Those lattices are
    then averaged at every absolute character position.

    With ``normalize=True``, a position is averaged over sampled paths that
    reach it, so every returned row sums to one. With ``normalize=False``, every
    position is divided by the total number of sampled paths; its row sum is the
    sampled estimate of the probability that the position exists.
    """
    if not sampled_paths:
        return probabilities.new_zeros((0, character_vocab_size))

    lattices = token_to_char_probs(
        probabilities,
        sampled_paths,
        token_to_char_ids,
        character_vocab_size,
    )
    max_character_length = max((lattice.shape[0] for lattice in lattices), default=0)
    rows: list[torch.Tensor] = []
    for position in range(max_character_length):
        samples_at_position = [
            lattice[position] for lattice in lattices if position < lattice.shape[0]
        ]
        summed = torch.stack(samples_at_position).sum(dim=0)
        denominator = len(samples_at_position) if normalize else len(sampled_paths)
        rows.append(summed / denominator)

    return (
        torch.stack(rows)
        if rows
        else probabilities.new_zeros((0, character_vocab_size))
    )


def main():

    vocabulary_tokens = {
        "<eos>": 0,
        "a": 1,
        "cat": 2,
        "sat": 3,
        "on": 4,
        "the": 5,
        "mat": 6,
    }
    vocabulary_chars = {"<eos>": 0}
    i = 1
    tok_to_char_vocab_mapping = defaultdict(list)
    char_to_tok_vocab_mapping = defaultdict(list)
    for ke, vals in vocabulary_tokens.items():
        if ke == "<eos>":
            continue
        for j, c in enumerate(ke):
            if c not in vocabulary_chars:
                vocabulary_chars[c] = i
                i += 1
            char_to_tok_vocab_mapping[c].append((vals, j))
            tok_to_char_vocab_mapping[vals].append(vocabulary_chars[c])
    char_to_tok_vocab_mapping["<eos>"].append((0, 0))
    tok_to_char_vocab_mapping[0].append(0)
    print(
        vocabulary_tokens,
        vocabulary_chars,
        char_to_tok_vocab_mapping,
        tok_to_char_vocab_mapping,
    )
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
    print(probabilities)

    sampled_lattices = top_p_sample_sequences(probabilities, 0.9, 100, eos_token_id=0)

    res = naive_subword_to_char(
        probabilities,
        sampled_lattices,
        tok_to_char_vocab_mapping,
        len(vocabulary_chars),
    )
    print(res.shape)
    token_labels = [
        token
        for token, _ in sorted(vocabulary_tokens.items(), key=lambda item: item[1])
    ]
    character_labels = [
        character
        for character, _ in sorted(vocabulary_chars.items(), key=lambda item: item[1])
    ]
    plot_probability_sequences(
        [probabilities, res],
        labels=[token_labels, character_labels],
        titles=["Token Probabilities", "Character Probabilities"],
    )


if __name__ == "__main__":
    main()
