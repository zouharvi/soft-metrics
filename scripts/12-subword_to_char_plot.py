from soft_metrics.subword_to_char_seqs import top_p_sample_sequences, tokens_to_char_dp
import torch 
from collections import defaultdict

def main():
    vocabulary_tokens = {
        "<eos>": 0,
        "a": 1,
        "the": 2,
        "quick":3,
        "agile":4,
        "smart":5,
        "lazy":6,
        "brown":7,
        "red":8,
        "white":9,
        "fox":10,
        "foxie":11,
        "dog":12,
        "sheep":13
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
    inv_char_vocab = {v: k for k, v in vocabulary_chars.items()}

    
    probabilities = torch.tensor(
        [
            [0.0, 0.2, 0.8, .0, .0, .0, .0, .0, .0, .0, .0, .0, .0,.0],
            [0.0, 0.0, 0.0, 0.4, 0.35, 0.15, 0.10, .0, .0, .0, .0, .0, .0,.0],
            [0.0, 0.0, 0.0, .0, .0, .0, .0, 0.75, 0.15, 0.10, .0, .0, .0,.0],
            [0.0, 0.0, 0.0, .0, .0, .0, .0, .0, .0, .0, 0.5, 0.3, 0.10,0.10],
            [1.0, 0.0, 0.0, .0, .0, .0, .0, .0, .0, .0, .0, .0, .0,.0],

        ]
    )


    sampled_lattices = top_p_sample_sequences(probabilities, 0.9, 100, eos_token_id=0)

    res = tokens_to_char_dp(
        probabilities,
        sampled_lattices,
        tok_to_char_vocab_mapping,
        len(vocabulary_chars),
    )
    for i in range(res.shape[0]):
        nz_probs = res[i].nonzero(as_tuple=True)[0]
        plus_sign = ""
        comma=""
        for count,idx in enumerate(nz_probs):
            if res[i,idx]*100.0>=1.0:
                if count==len(nz_probs)-1:
                    comma=","
                print(f"{plus_sign}word({res[i,idx]*100.0}%)[{inv_char_vocab[idx.item()]}]{comma}")
                plus_sign="+"
                
        


if __name__=="__main__":
    main()