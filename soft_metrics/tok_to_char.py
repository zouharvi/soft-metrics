"""Utilities for sampling token sequences before character marginalization."""

import torch
from collections import defaultdict
from collections.abc import Mapping, Sequence

def _top_p_distribution(distribution: torch.Tensor, p: float) -> tuple[torch.Tensor, torch.Tensor]:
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
    L: int | None = None
) -> list[torch.Tensor]:
    """Independently sample ``k`` paths from position-wise distributions.

    At each of the ``L`` positions, every active path independently samples one
    token from that position's top-p nucleus. A sampled EOS token is included in
    its path and stops only that path. The result always contains exactly ``k``
    paths, each with length at most ``L``.
    """
    if L is None:
        L=probabilities.shape[0]*2

    paths: list[list[torch.Tensor]] = [[] for _ in range(k)]
    active_paths = list(range(k))

    for distribution in probabilities:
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
            if len(paths[path_index])==L-1 and sampled_id.item()!=eos_token_id:
                #discard sampled index if reached max length and use eos id instead
                sampled_id = torch.tensor(eos_token_id)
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


def marginalize_token_distributions_over_paths(
    probabilities: torch.Tensor,
    sampled_paths: list[torch.Tensor],
    token_to_char_ids: Mapping[int, Sequence[int]] | Sequence[Sequence[int]],
    character_vocab_size: int,
) -> list[torch.Tensor]:
    """Convert token distributions into character distributions per path.

    A sampled token supplies the character-prefix history used to align the
    vocabulary at that token position. For each next character, probabilities
    of all vocabulary tokens beginning with ``history + character`` are gathered
    and summed. The row is normalized over characters compatible with the
    current history. Character rows from consecutive sampled tokens are then
    concatenated, producing one variable-length character lattice per path.
    """
    if probabilities.ndim != 2:
        raise ValueError("probabilities must have shape (L, vocabulary_size)")
    if not torch.is_floating_point(probabilities):
        raise TypeError("probabilities must be a floating-point tensor")
    if isinstance(character_vocab_size, bool) or character_vocab_size < 1:
        raise ValueError("character_vocab_size must be a positive integer")

    vocabulary_size = probabilities.shape[1]
    try:
        token_characters = [tuple(token_to_char_ids[token_id]) for token_id in range(vocabulary_size)]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("token_to_char_ids must define every token ID") from error

    if any(
        char_id < 0 or char_id >= character_vocab_size
        for token in token_characters
        for char_id in token
    ):
        raise ValueError("token_to_char_ids contains a character outside the vocabulary")

    results: list[torch.Tensor] = []
    for path in sampled_paths:
        if path.ndim != 1 or path.dtype != torch.long:
            raise ValueError("every sampled path must be a one-dimensional long tensor")
        if path.shape[0] > probabilities.shape[0]:
            raise ValueError("a sampled path is longer than probabilities")

        character_rows: list[torch.Tensor] = []
        observed_characters: list[int] = []
        for position, sampled_token in enumerate(path.tolist()):
            if not 0 <= sampled_token < vocabulary_size:
                raise ValueError("sampled path contains a token outside the vocabulary")

            history: tuple[int, ...] = ()
            for observed_character in token_characters[sampled_token]:
                per_character: list[torch.Tensor] = []
                for candidate_character in range(character_vocab_size):
                    prefix = history + (candidate_character,)
                    matching_tokens = [
                        token_id
                        for token_id, characters in enumerate(token_characters)
                        if characters[:len(prefix)] == prefix
                    ]
                    if matching_tokens:
                        indices = torch.tensor(
                            matching_tokens,
                            dtype=torch.long,
                            device=probabilities.device,
                        )
                        per_character.append(
                            torch.gather(probabilities[position], 0, indices).sum()
                        )
                    else:
                        per_character.append(probabilities.new_zeros(()))

                character_distribution = torch.stack(per_character)
                mass = character_distribution.sum()
                if mass.item() <= 0:
                    raise ValueError(
                        "sampled token prefix has zero mass in its token distribution"
                    )
                character_rows.append(character_distribution / mass)
                observed_characters.append(observed_character)
                history += (observed_character,)

        lattice = (
            torch.stack(character_rows)
            if character_rows
            else probabilities.new_zeros((0, character_vocab_size))
        )
        #sanity check: tokens sequence probability of the current path matches it corresponding character sequence probability
        with torch.no_grad():
            character_indices = torch.tensor(
                observed_characters, dtype=torch.long, device=probabilities.device
            ).unsqueeze(1)
            character_log_probability = (
                lattice.gather(1, character_indices).double().log().sum()
            )
            token_log_probability = (
                probabilities[:path.shape[0]]
                .gather(1, path.to(device=probabilities.device).unsqueeze(1))
                .double().log().sum()
            )
            print(character_log_probability,token_log_probability)
            if not torch.isclose(
                character_log_probability, token_log_probability, rtol=1e-5, atol=1e-6
            ):
                raise AssertionError(
                    "character sequence probability does not match token sequence probability"
                )
        results.append(lattice)

    return results


def approximate_character_distribution(
    probabilities: torch.Tensor,
    sampled_paths: list[torch.Tensor],
    token_to_char_ids: Mapping[int, Sequence[int]] | Sequence[Sequence[int]],
    character_vocab_size: int,
    normalize: bool = True,
) -> torch.Tensor:
    """Approximate one character sequence using only sampled token lattices.

    Each sampled token path is first converted to an aligned character lattice
    by :func:`marginalize_token_distributions_over_paths`. Those lattices are
    then averaged at every absolute character position.

    With ``normalize=True``, a position is averaged over sampled paths that
    reach it, so every returned row sums to one. With ``normalize=False``, every
    position is divided by the total number of sampled paths; its row sum is the
    sampled estimate of the probability that the position exists.
    """
    if not sampled_paths:
        return probabilities.new_zeros((0, character_vocab_size))

    lattices = marginalize_token_distributions_over_paths(
        probabilities,
        sampled_paths,
        token_to_char_ids,
        character_vocab_size,
    )
    max_character_length = max((lattice.shape[0] for lattice in lattices), default=0)
    rows: list[torch.Tensor] = []
    for position in range(max_character_length):
        samples_at_position = [
            lattice[position]
            for lattice in lattices
            if position < lattice.shape[0]
        ]
        summed = torch.stack(samples_at_position).sum(dim=0)
        denominator = (
            len(samples_at_position) if normalize else len(sampled_paths)
        )
        rows.append(summed / denominator)

    return (
        torch.stack(rows)
        if rows
        else probabilities.new_zeros((0, character_vocab_size))
    )


def plot_probability_sequences(
    token_probabilities: torch.Tensor,
    character_probabilities: torch.Tensor,
    token_labels: Sequence[str] | None = None,
    character_labels: Sequence[str] | None = None,
    show: bool = True,
):
    """Plot token and corresponding character probabilities as heatmaps.

    Rows represent sequence positions and columns represent vocabulary entries.
    The function returns ``(figure, axes)`` so callers can further customize or
    save the plot. Matplotlib is imported lazily to keep plotting optional.
    """
    if token_probabilities.ndim != 2 or character_probabilities.ndim != 2:
        raise ValueError("both probability tensors must be two-dimensional")
    if token_labels is not None and len(token_labels) != token_probabilities.shape[1]:
        raise ValueError("token_labels must match the token vocabulary size")
    if (
        character_labels is not None
        and len(character_labels) != character_probabilities.shape[1]
    ):
        raise ValueError("character_labels must match the character vocabulary size")

    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    plots = (
        (axes[0], token_probabilities, token_labels, "Token probabilities"),
        (axes[1], character_probabilities, character_labels, "Character probabilities"),
    )
    for axis, values, labels, title in plots:
        image = axis.imshow(
            values.detach().cpu().numpy(),
            aspect="auto",
            interpolation="nearest",
            vmin=0.0,
            vmax=1.0,
            cmap="viridis",
        )
        axis.set_title(title)
        axis.set_xlabel("Vocabulary")
        axis.set_ylabel("Sequence position")
        axis.set_yticks(range(values.shape[0]))
        if labels is not None:
            axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        figure.colorbar(image, ax=axis, label="Probability")

    if show:
        plt.show()
    return figure, axes


if __name__=="__main__":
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

    res = approximate_character_distribution(probabilities,
                                                     sampled_lattices, 
                                                     tok_to_char_vocab_mapping, 
                                                     len(vocabulary_chars)
                                                     )
    print(res.shape)
    token_labels = [token for token, _ in sorted(vocabulary_tokens.items(), key=lambda item: item[1])]
    character_labels = [
        character for character, _ in sorted(vocabulary_chars.items(), key=lambda item: item[1])
    ]
    plot_probability_sequences(
        probabilities,
        res,
        token_labels=token_labels,
        character_labels=character_labels,
    )
