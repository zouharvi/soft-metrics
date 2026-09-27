from soft_chrf.tok_to_char import approximate_character_distribution, top_p_sample_sequences
from soft_chrf.subword_to_char_seqs import naive_subword_to_char
import torch
from soft_chrf.utils import plot_probability_sequences
from collections import defaultdict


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
    token_labels = [token for token, _ in sorted(vocabulary_tokens.items(), key=lambda item: item[1])]
    character_labels = [
            character for character, _ in sorted(vocabulary_chars.items(), key=lambda item: item[1])
        ]


    #sampling
    sampled_lattices = top_p_sample_sequences(probabilities,0.9,100,eos_token_id=0)

    res_approx = approximate_character_distribution(probabilities,
                                                     sampled_lattices, 
                                                     tok_to_char_vocab_mapping, 
                                                     len(vocabulary_chars)
                                                     )
    
    
    #exact
    res_exact = naive_subword_to_char(probabilities,sampled_lattices,tok_to_char_vocab_mapping,len(vocabulary_chars))

    plot_probability_sequences(probabilities=[probabilities, res_approx, res_exact],
            labels=[token_labels, character_labels, character_labels],
            titles=["Token Probability","Approx Char Probability","Exact Char Probability"]
        )

    


