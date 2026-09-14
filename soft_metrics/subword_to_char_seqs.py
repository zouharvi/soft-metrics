"""
Strategies for going from sequences of subword probabilities from model output to sequences of character probabilities.
"""
import torch

def naive_subword_to_char(steps, char2id):
    """
    Simply constructs all sequences of subwords and computes the aggregated character distributions at each position.
    Uses DP to avoid exponential complexity.
    steps: list[dict[str, Tensor]]
        e.g. [{"the": .5, "a": .3, ...}, {"cat": .5, "dog": .5}, ...]
    char2id: dict[str, int], must contain "<eos>", e.g. {"a": 0, "b": 1, "c": 2, ...}
    returns: char_probs: [max_char_len + 1, num_chars]
    """
    max_len = sum(max(map(len, step)) for step in steps)

    dp = torch.zeros(max_len + 1)
    dp[0] = 1.0

    char_probs = torch.zeros(max_len + 1, len(char2id))

    for step in steps:
        new_dp = torch.zeros_like(dp)

        for pos in range(max_len + 1):
            for token, p in step.items():
                if pos + len(token) > max_len:
                    continue
                mass = dp[pos] * p
                for k, c in enumerate(token):
                    char_probs[pos + k, char2id[c]] += mass

                new_dp[pos + len(token)] += mass # end position becomes a possible start for next step

        dp = new_dp

    char_probs[:, char2id["<eos>"]] += dp

    return char_probs

def efficient_subword_to_char(steps, char2id):
    "Efficient implemention: above can be improved"
    raise NotImplementedError("Todo")

def main():
    steps = [
        {"the": .5, "a": .3, "happy": .1, "what": .1},
        {"cat": .5, "dog": .5},
        {"went": 1.0},
    ]

    char2id = {c: i for i, c in enumerate("abcdefghijklmnopqrstuvwxyz")}
    char2id["<eos>"] = len(char2id)
    char_probs = naive_subword_to_char(steps, char2id)
    # print list of dicts
    id2char = {i: c for c, i in char2id.items()}
    for i in range(char_probs.shape[0]):
        print(f"Position {i}:")
        for c, p in enumerate(char_probs[i]):
            if p > 0:
                print(f"  {id2char[c]}: {p:.3f}")

if __name__ == "__main__":
    main()