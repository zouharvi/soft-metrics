import argparse
import collections
import functools
import json
import math
import os
import random
import re
import time

import langid
import spacy
import torch
import tqdm
from simalign import SentenceAligner
from transformers import AutoModelForCausalLM, AutoTokenizer

from soft_metrics.compute import (
    hard_bleu,
    hard_chrf,
    hard_rouge,
    soft_bleu,
    soft_char_matches,
    soft_chrf,
    soft_position_matches,
    soft_rouge,
)
from soft_metrics.compute_others import casas_loss, wang_loss, zhukov_loss
from soft_metrics.subword_to_char_seqs import ZeroMassError, token_to_char_probs
from soft_metrics.utils import get_data_raw, mean_and_ci, str_to_tensor

LANGS = "eng_Latn---deu_Latn"
PROMPT = (
    "Translate the following English text into German. "
    "Output only the translation.\n\n{src}"
)
HELD_OUT = 40
SOFT_METRICS = {
    "chrf": (soft_chrf, 6),
    "bleu": (soft_bleu, 4),
    "rouge": (soft_rouge, 1),
}
APPROXES = ["upper", "center", "lower"]
BASELINE_LOSSES = {"zhukov": zhukov_loss, "wang": wang_loss, "casas": casas_loss}
REWARDS = {
    "chrf": hard_chrf,
    "bleu": lambda hyp, ref: hard_bleu(list(hyp), list(ref), tokenize=False),
    "rouge": lambda hyp, ref: hard_rouge(list(hyp), list(ref), tokenize=False),
}
REINFORCE_METHODS = {
    f"reinforce_{name}_{samples}": (reward, samples)
    for name, reward in REWARDS.items()
    for samples in [100, 1000]
}
BASELINE_METHODS = [*BASELINE_LOSSES, *REINFORCE_METHODS]
OURS_SOURCE = "soft_log_chrf_center"
OURS_GRADIENT = "soft_chrf_center"
OURS_MATCH = "match_chrf_center"
PRIMARY = {
    "source": [
        (OURS_SOURCE, "attention"),
        *[(OURS_SOURCE, b) for b in BASELINE_METHODS],
    ],
    "output": [
        (OURS_MATCH, OURS_GRADIENT),
        (OURS_MATCH, "occlusion"),
        *[(OURS_MATCH, b) for b in BASELINE_METHODS],
        *[(OURS_GRADIENT, b) for b in BASELINE_METHODS],
    ],
}


def load_data(args: argparse.Namespace) -> list[str]:
    sources = [
        item.src
        for item in get_data_raw(cleaned=True)
        if item.langs == LANGS
        and item.src
        and item.ref
        and args.min_words <= len(item.src.split()) < args.max_words
    ]
    if not sources:
        raise ValueError(
            "No English-German sources found, delete data/wmt26-pearmut.json to rebuild it"
        )
    random.Random(0).shuffle(sources)
    return random.Random(args.seed).sample(
        sources[HELD_OUT:], k=min(args.items, len(sources) - HELD_OUT)
    )


def is_candidate(tok, pos: list[str]) -> bool:
    return tok.pos_ in pos and tok.is_alpha and len(tok.text) >= 3 and not tok.is_stop


def build_pool(docs: list, pos: list[str]) -> dict[str, list[str]]:
    pool = collections.defaultdict(set)
    for doc in docs:
        for tok in doc:
            if is_candidate(tok, pos):
                pool[tok.tag_].add(tok.text.lower())
    return {tag: sorted(words) for tag, words in pool.items()}


def corrupt(
    doc, pool: dict[str, list[str]], pos: list[str], rng: random.Random
) -> tuple[str, int, str, str, str] | None:
    words = {tok.text.lower() for tok in doc}
    candidates = [
        tok
        for tok in doc
        if is_candidate(tok, pos)
        and any(w not in words for w in pool.get(tok.tag_, []))
    ]
    if not candidates:
        return None
    tok = rng.choice(candidates)
    replacement = rng.choice([w for w in pool[tok.tag_] if w not in words])
    if tok.text[0].isupper():
        replacement = replacement.capitalize()
    text = doc.text[: tok.idx] + replacement + doc.text[tok.idx + len(tok.text) :]
    return text, tok.idx, tok.text, replacement, tok.pos_


def word_units(doc) -> list[tuple[int, int]]:
    return [
        (tok.idx, tok.idx + len(tok.text))
        for tok in doc
        if not tok.is_punct and not tok.is_space
    ]


def unit_at(units: list[tuple[int, int]], start: int) -> int | None:
    return next((u for u, (s, _) in enumerate(units) if s == start), None)


def encode_prompt(
    tokenizer, text: str, units: list[tuple[int, int]]
) -> tuple[list[int], list[tuple[int, int]]]:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT.format(src=text)}],
        add_generation_prompt=True,
        tokenize=False,
    )
    offset = prompt.rindex(text)
    enc = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    token_units = [
        (t, u)
        for t, (start, end) in enumerate(enc["offset_mapping"])
        for u, (unit_start, unit_end) in enumerate(units)
        if start < offset + unit_end and end > offset + unit_start
    ]
    return enc["input_ids"], token_units


@functools.cache
def special_ids(tokenizer) -> frozenset[int]:
    return frozenset(
        i for i, token in tokenizer.added_tokens_decoder.items() if token.special
    )


@functools.cache
def empty_ids(tokenizer) -> list[int]:
    strings = token_strings(tokenizer, list(range(len(tokenizer))))
    return [i for i, s in enumerate(strings) if s == ""]


def translate(model, tokenizer, prompt_ids: list[int], args) -> list[int]:
    ids = torch.tensor([prompt_ids], device=model.device)
    with torch.no_grad():
        out = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    hyp_ids = []
    for t in out[0, len(prompt_ids) :].tolist():
        if t in eos:
            break
        hyp_ids.append(t)
    return hyp_ids


def token_strings(tokenizer, ids: list[int]) -> list[str]:
    special = special_ids(tokenizer)
    return [
        ""
        if t in special or re.fullmatch(r"<0x[0-9A-F]{2}>", s)
        else s.replace("▁", " ")
        for t, s in zip(ids, tokenizer.convert_ids_to_tokens(ids))
    ]


def token_words(strings: list[str]) -> tuple[list[int], list[str]]:
    word_of = []
    word = -1
    boundary = True
    for s in strings:
        if s.strip() and (boundary or s[:1].isspace()):
            word += 1
        word_of.append(max(word, 0))
        boundary = not s.strip() or s[-1:].isspace()
    words = [""] * (max(word_of) + 1)
    for w, s in zip(word_of, strings):
        words[w] += s
    return word_of, [w.strip() for w in words]


def clock() -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def forward(model, ids: list[int]):
    embeds = model.get_input_embeddings()(torch.tensor([ids], device=model.device))
    embeds = embeds.detach().requires_grad_(True)
    return embeds, model(inputs_embeds=embeds, output_attentions=True)


def unit_scores(
    values: list[float], token_units: list[tuple[int, int]], num_units: int
) -> list[float]:
    scores = [0.0] * num_units
    for t, u in token_units:
        scores[u] += values[t]
    return scores


def aggregate(
    token_values: dict[str, list[float]],
    token_units: list[tuple[int, int]],
    num_units: int,
) -> dict[str, list[float]]:
    return {
        method: unit_scores(values, token_units, num_units)
        for method, values in token_values.items()
    }


def output_probs(logits: torch.Tensor, tokenizer, args) -> torch.Tensor:
    empty = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
    empty[[i for i in empty_ids(tokenizer) if i < logits.shape[-1]]] = True
    return (logits / args.temperature).masked_fill(empty, -math.inf).softmax(-1)


def soft_setup(tokenizer, full_probs, decoded_ids, ref, args) -> dict:
    path_ids = torch.tensor(decoded_ids, device=full_probs.device)
    _, top_ids = full_probs.topk(args.top_k, dim=-1)
    missing = ~(top_ids == path_ids[:, None]).any(dim=-1)
    top_ids[missing, -1] = path_ids[missing]
    vocab_ids = sorted(set(top_ids.flatten().tolist()))
    vocab_strings = token_strings(tokenizer, vocab_ids)
    strings = sorted(set(vocab_strings))
    string_ids = {s: i for i, s in enumerate(strings)}
    column = {v: string_ids[s] for v, s in zip(vocab_ids, vocab_strings)}
    chars = sorted(set("".join(strings)) | set(ref))
    char_ids = {c: i for i, c in enumerate(chars)}
    end_of_token = len(chars)
    ref_chars = str_to_tensor(ref, chars).to(full_probs.device)
    return {
        "top_ids": top_ids,
        "columns": torch.tensor(
            [[column[v] for v in row] for row in top_ids.tolist()],
            device=full_probs.device,
        ),
        "vocab_size": len(strings),
        "strings": strings,
        "token_chars": [[char_ids[c] for c in s] + [end_of_token] for s in strings],
        "num_chars": len(chars) + 1,
        "path": torch.tensor([column[t] for t in decoded_ids], dtype=torch.long),
        "ref": torch.nn.functional.pad(ref_chars, (0, 1)),
    }


def top_k_probs(full_probs: torch.Tensor, setup: dict) -> torch.Tensor:
    top_probs = full_probs.gather(1, setup["top_ids"])
    top_probs = top_probs / top_probs.sum(-1, keepdim=True)
    return torch.zeros(
        len(top_probs), setup["vocab_size"], device=full_probs.device
    ).scatter_add(1, setup["columns"], top_probs)


def char_probs(probs: torch.Tensor, setup: dict) -> torch.Tensor:
    lattice = token_to_char_probs(
        probs,
        [setup["path"]],
        setup["token_chars"],
        setup["num_chars"],
        check=False,
    )[0]
    lengths = torch.tensor(
        [len(setup["token_chars"][c]) for c in setup["path"].tolist()]
    )
    keep = torch.ones(len(lattice), dtype=torch.bool)
    keep[lengths.cumsum(0) - 1] = False
    return lattice[keep.to(lattice.device)]


def reinforce_score(
    probs: torch.Tensor, setup: dict, ref: str, reward, samples: int
) -> torch.Tensor:
    sampled = torch.multinomial(probs.detach(), samples, replacement=True)
    rewards = torch.tensor(
        [
            reward("".join(setup["strings"][c] for c in sample), ref)
            for sample in sampled.T.tolist()
        ],
        device=probs.device,
    )
    log_probs = probs.gather(1, sampled).log().sum(0)
    return ((rewards - rewards.mean()) * log_probs).mean()


def embed_norms(grad: torch.Tensor) -> list[float]:
    return grad[0].float().norm(dim=-1).tolist()


def path_gradient(grad: torch.Tensor, setup: dict) -> list[float]:
    return (-grad.gather(1, setup["path"].to(grad.device)[:, None])[:, 0]).tolist()


def soft_attribution(
    model, tokenizer, prompt_ids, decoded_ids, ref, times, args
) -> tuple[dict, dict]:
    start_t = clock()
    embeds, out = forward(model, prompt_ids + decoded_ids)
    start = len(prompt_ids) - 1
    logits = out.logits[0, start : start + len(decoded_ids)].float()
    full_probs = output_probs(logits, tokenizer, args)
    setup = soft_setup(tokenizer, full_probs.detach(), decoded_ids, ref, args)
    probs = top_k_probs(full_probs, setup)
    times["forward"] = clock() - start_t

    start_t = clock()
    path = char_probs(probs, setup)
    times["conversion"] = clock() - start_t
    token_lengths = [len(setup["token_chars"][c]) - 1 for c in setup["path"].tolist()]

    attention = torch.stack(out.attentions).detach().float().mean(dim=(0, 2))[0]
    source_tokens = {"attention": attention[start:-1].mean(dim=0).tolist()}
    output_tokens = {}
    for name, (metric, order) in SOFT_METRICS.items():
        for approx in APPROXES:
            start_t = clock()
            score = metric(path, setup["ref"], approx=approx)
            (grad_probs,) = torch.autograd.grad(score, probs, retain_graph=True)
            output_tokens[f"soft_{name}_{approx}"] = path_gradient(grad_probs, setup)
            positions = soft_position_matches(path, setup["ref"], order, approx)
            log_score = -torch.log(torch.cat(positions) + args.log_eps).mean()
            (grad_embeds,) = torch.autograd.grad(log_score, embeds, retain_graph=True)
            source_tokens[f"soft_log_{name}_{approx}"] = embed_norms(grad_embeds)
            unmatched = 1 - soft_char_matches(positions, len(path)).detach()
            output_tokens[f"match_{name}_{approx}"] = [
                chars.mean().item() for chars in unmatched.split(token_lengths)
            ]
            times[f"soft_{name}_{approx}"] = clock() - start_t

    for method in BASELINE_METHODS:
        start_t = clock()
        if method in BASELINE_LOSSES:
            score = -BASELINE_LOSSES[method](path, setup["ref"])
        else:
            reward, samples = REINFORCE_METHODS[method]
            score = reinforce_score(probs, setup, ref, reward, samples)
        grad_embeds, grad_probs = torch.autograd.grad(
            score, [embeds, probs], retain_graph=True
        )
        source_tokens[method] = embed_norms(grad_embeds)
        output_tokens[method] = path_gradient(grad_probs, setup)
        times[method] = clock() - start_t
    return source_tokens, output_tokens


def output_occlusion(words: list[str], ref: str) -> list[float]:
    base = hard_chrf(" ".join(words), ref)
    return [
        (hard_chrf(" ".join(words[:i] + words[i + 1 :]), ref) - base) * 100
        for i in range(len(words))
    ]


def rank_of(scores: list[float], target: int) -> float:
    higher = sum(s > scores[target] for s in scores)
    ties = sum(s == scores[target] for i, s in enumerate(scores) if i != target)
    return 1 + higher + ties / 2


def process_item(src, model, tokenizer, nlp, aligner, pool, rng, args) -> dict | str:
    corrupted = corrupt(nlp(src), pool, args.pos, rng)
    if corrupted is None:
        return "no_candidate"
    text, target_start, original, replacement, pos = corrupted
    units = word_units(nlp(text))
    target = unit_at(units, target_start)
    if target is None or unit_at(word_units(nlp(src)), target_start) is None:
        return "no_target"

    clean_ids, _ = encode_prompt(tokenizer, src, [])
    prompt_ids, token_units = encode_prompt(tokenizer, text, units)
    ref = tokenizer.decode(translate(model, tokenizer, clean_ids, args)).strip()
    hyp_ids = translate(model, tokenizer, prompt_ids, args)
    decoded_strings = token_strings(tokenizer, hyp_ids)
    if not hyp_ids or "" in decoded_strings:
        return "empty_output"
    hyp = tokenizer.decode(hyp_ids).strip()
    if hyp == ref:
        return "unchanged"
    if langid.classify(hyp)[0] != "de" or langid.classify(ref)[0] != "de":
        return "not_german"

    times = {}
    try:
        source_tokens, output_tokens = soft_attribution(
            model, tokenizer, prompt_ids, hyp_ids, ref, times, args
        )
    except ZeroMassError:
        return "zero_mass"
    source_scores = aggregate(source_tokens, token_units, len(units))
    source_scores["random"] = [rng.random() for _ in units]

    word_of, words = token_words(decoded_strings)
    output_scores = aggregate(output_tokens, list(enumerate(word_of)), len(words))
    output_scores["occlusion"] = output_occlusion(words, ref)
    output_scores["random"] = [rng.random() for _ in words]
    if not all(
        math.isfinite(v)
        for scores in [*source_scores.values(), *output_scores.values()]
        for v in scores
    ):
        return "nan_scores"

    alignment = aligner.get_word_aligns([text[s:e] for s, e in units], words)["itermax"]
    assert all(t < len(words) for _, t in alignment)
    aligned = sorted({t for s, t in alignment if s == target})

    return {
        "src": src,
        "corrupted": text,
        "original": original,
        "replacement": replacement,
        "pos": pos,
        "ref": ref,
        "hyp": hyp,
        "times": times,
        "source": {
            "units": [text[s:e] for s, e in units],
            "target": target,
            "scores": source_scores,
            "ranks": {m: rank_of(s, target) for m, s in source_scores.items()},
        },
        "output": {
            "words": words,
            "aligned": aligned,
            "scores": output_scores,
            "ranks": {
                m: min(rank_of(s, t) for t in aligned) for m, s in output_scores.items()
            }
            if aligned
            else None,
        },
    }


def paired_bootstrap(a: list[float], b: list[float], args) -> dict:
    diff = torch.tensor(a) - torch.tensor(b)
    generator = torch.Generator().manual_seed(args.seed)
    idx = torch.randint(0, len(diff), (args.bootstrap, len(diff)), generator=generator)
    means = diff[idx].mean(dim=1)
    low, high = torch.quantile(means, torch.tensor([0.025, 0.975])).tolist()
    p = 2 * min((means <= 0).float().mean().item(), (means >= 0).float().mean().item())
    return {
        "n": len(diff),
        "mrr_diff": diff.mean().item(),
        "ci_low": low,
        "ci_high": high,
        "p": min(p, 1.0),
    }


def rank_summary(ranks: list[dict[str, float]]) -> dict:
    return {
        method: mean_and_ci([1 / r[method] for r in ranks])
        for method in (ranks[0] if ranks else [])
    }


def primary_comparisons(
    source_ranks: list[dict], output_ranks: list[dict], args: argparse.Namespace
) -> dict:
    return {
        side: {
            f"{a}_vs_{b}": paired_bootstrap(
                [1 / r[a] for r in ranks], [1 / r[b] for r in ranks], args
            )
            for a, b in PRIMARY[side]
            if ranks
        }
        for side, ranks in [("source", source_ranks), ("output", output_ranks)]
    }


def summarize(items: list[dict], skipped: dict, args: argparse.Namespace) -> dict:
    source_ranks = [x["source"]["ranks"] for x in items]
    output_ranks = [
        x["output"]["ranks"] for x in items if x["output"]["ranks"] is not None
    ]
    return {
        "config": vars(args) | {"evaluated": len(items), "skipped": skipped},
        "source": rank_summary(source_ranks),
        "output": rank_summary(output_ranks),
        "unaligned": len(items) - len(output_ranks),
        "times": {
            key: mean_and_ci([x["times"][key] for x in items])
            for key in (items[0]["times"] if items else [])
        },
        "primary": primary_comparisons(source_ranks, output_ranks, args),
    }


def main(args: argparse.Namespace):
    os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")
    data = load_data(args)
    langid.set_languages(["de", "en"])
    nlp = spacy.load("en_core_web_sm")
    pool = build_pool(list(nlp.pipe(data)), args.pos)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="eager"
    ).to(args.device)
    model.eval().requires_grad_(False)
    aligner = SentenceAligner(
        model="bert", token_type="bpe", matching_methods="i", device=args.device
    )

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    items = []
    skipped = collections.Counter()
    for src in tqdm.tqdm(data):
        result = process_item(src, model, tokenizer, nlp, aligner, pool, rng, args)
        if isinstance(result, str):
            skipped[result] += 1
        else:
            items.append(result)

    os.makedirs(args.out_dir, exist_ok=True)
    summary = summarize(items, dict(skipped), args)
    for name, content in [("summary", summary), ("items", items)]:
        with open(os.path.join(args.out_dir, f"{name}.json"), "w") as f:
            json.dump(content, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=int, default=200)
    parser.add_argument("--model", default="google/gemma-3-1b-it")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--log-eps", type=float, default=1e-3)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--pos", nargs="+", default=["NOUN", "VERB"])
    parser.add_argument("--min-words", type=int, default=10)
    parser.add_argument("--max-words", type=int, default=60)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out-dir", default="computed/toy_outputs/12c")
    main(parser.parse_args())
