import argparse
import collections
import functools
import json
import math
import os
import random
import re
import time
from typing import Any, cast

import langid
import matplotlib.patches
import matplotlib.pyplot as plt
import scipy.stats
import spacy
import torch
import tqdm
from simalign import SentenceAligner
from transformers import AutoModelForCausalLM, AutoTokenizer

from soft_metrics.compute import (
    APPROX,
    hard_chrf,
    soft_char_matches,
    soft_chrf,
    soft_position_matches,
)
from soft_metrics.compute_baselines import (
    casas_loss,
    soft_dtw_loss,
    wang_loss,
    zhukov_loss,
)
from soft_metrics.subword_to_char_seqs import (
    ZeroMassError,
    naive_subword_to_char,
    token_to_char_probs,
)
from soft_metrics.utils import get_data_raw, mean_and_ci, str_to_tensor

LANGS = "eng_Latn---deu_Latn"
PROMPT = (
    "Translate the following English text into German. "
    "Output only the translation.\n\n{src}"
)
CONVERSIONS = {"path": "path", "dp": "DP"}
APPROXES = ["upper", "center", "lower"]
SOFT_METHODS = [f"soft_{c}_{a}" for c in CONVERSIONS for a in APPROXES]
BASELINE_LOSSES = {
    "zhukov": zhukov_loss,
    "wang": wang_loss,
    "casas": casas_loss,
    "soft_dtw": soft_dtw_loss,
}
REINFORCE_SAMPLES = {"reinforce_100": 100, "reinforce_1000": 1000}
BASELINE_METHODS = [*BASELINE_LOSSES, *REINFORCE_SAMPLES]
GRADIENT_LABELS = {
    f"soft_{c}_{a}": f"Soft ChrF ({name}, {a})"
    for c, name in CONVERSIONS.items()
    for a in APPROXES
} | {
    "ce": "Cross-entropy",
    "zhukov": "Zhukov et al.",
    "wang": "Wang et al.",
    "casas": "Casas et al.",
    "soft_dtw": "Soft-DTW",
    "reinforce_100": "REINFORCE ×100",
    "reinforce_1000": "REINFORCE ×1k",
}
METHOD_LABELS = (
    GRADIENT_LABELS
    | {f"{m}_gxi": f"{label}, grad×input" for m, label in GRADIENT_LABELS.items()}
    | {
        "soft_path_center_ig": "Soft ChrF (path, center), IG",
        "soft_log_path_center": "Soft match (path, center), -log",
        "soft_log_path_center_gxi": "Soft match (path, center), -log, grad×input",
        "match_path_center": "Soft match (path, center), unmatched",
        "ce_ig": "Cross-entropy, IG",
        "attention": "Attention",
        "occlusion": "Occlusion (hard ChrF)",
        "absent": "Absent from reference",
        "length": "Token count",
        "random": "Random",
    }
)
PRIMARY = {
    "source": [
        ("soft_path_center", "ce"),
        ("soft_log_path_center", "ce"),
        ("soft_log_path_center", "soft_path_center"),
        ("soft_log_path_center", "attention"),
        *[("soft_log_path_center", b) for b in BASELINE_METHODS],
        *[("soft_path_center", b) for b in BASELINE_METHODS],
    ],
    "output": {
        "translation": [
            ("match_path_center", "soft_path_center"),
            ("match_path_center", "length"),
            ("match_path_center", "occlusion"),
            ("match_path_center", "absent"),
            *[("match_path_center", b) for b in BASELINE_METHODS],
            *[("soft_path_center", b) for b in BASELINE_METHODS],
        ],
        "reference": [
            ("soft_path_center", "ce"),
            ("match_path_center", "ce"),
            ("match_path_center", "soft_path_center"),
            ("match_path_center", "length"),
        ],
    },
}
AGREEMENT = ("soft_path_center", "occlusion")


def load_data(args: argparse.Namespace) -> list[tuple[str, str]]:
    pairs = [
        (item.src, ref)
        for item in get_data_raw(cleaned=True)
        if item.langs == LANGS and item.src
        for ref in [
            item.ref
            if args.reference in ["human", "clean"]
            else item.systems.get(args.reference)
        ]
        if ref
    ]
    pairs = [
        (src, ref)
        for src, ref in pairs
        if args.min_words <= len(src.split()) < args.max_words
    ]
    if not pairs:
        raise ValueError(
            "No English-German sources found, delete data/wmt26-pearmut.json to rebuild it"
        )
    random.Random(0).shuffle(pairs)
    pairs = pairs[: args.tune_size] if args.split == "tune" else pairs[args.tune_size :]
    return random.Random(args.seed).sample(pairs, k=min(args.items, len(pairs)))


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


def forward(model, ids: list[int], attentions: bool):
    embeds = model.get_input_embeddings()(torch.tensor([ids], device=model.device))
    embeds = embeds.detach().requires_grad_(True)
    return embeds, model(inputs_embeds=embeds, output_attentions=attentions)


def unit_scores(
    values: list[float], token_units: list[tuple[int, int]], num_units: int
) -> list[float]:
    scores = [0.0] * num_units
    for t, u in token_units:
        scores[u] += values[t]
    return scores


def unit_means(
    values: list[float], token_units: list[tuple[int, int]], num_units: int
) -> list[float]:
    counts = unit_scores([1.0] * len(values), token_units, num_units)
    return [
        s / c if c else 0.0
        for s, c in zip(unit_scores(values, token_units, num_units), counts)
    ]


def aggregate(
    token_values: dict[str, list[float]],
    token_units: list[tuple[int, int]],
    num_units: int,
) -> dict[str, list[float]]:
    scores = {}
    for method, values in token_values.items():
        scores[method] = unit_scores(values, token_units, num_units)
        scores[f"{method}_mean"] = unit_means(values, token_units, num_units)
    return scores


def gradient_scores(grad: torch.Tensor, embeds: torch.Tensor) -> dict[str, list[float]]:
    grad, embeds = grad[0].float(), embeds[0].detach().float()
    return {
        "": grad.norm(dim=-1).tolist(),
        "_gxi": (grad * embeds).sum(-1).abs().tolist(),
    }


def integrated_gradients(model, embeds, token_units, score_fn, args) -> list[float]:
    x = embeds.detach()
    baseline = x.clone()
    baseline[0, sorted({t for t, _ in token_units})] = 0
    total = torch.zeros_like(x, dtype=torch.float)
    for step in range(1, args.ig_steps + 1):
        interpolated = baseline + step / args.ig_steps * (x - baseline)
        interpolated.requires_grad_(True)
        logits = model(inputs_embeds=interpolated).logits
        (grad,) = torch.autograd.grad(score_fn(logits), interpolated)
        total += grad.float()
    return ((x - baseline).float() * total / args.ig_steps)[0].sum(-1).abs().tolist()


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
        "length": len("".join(token_strings(tokenizer, decoded_ids))),
        "ref": torch.nn.functional.pad(ref_chars, (0, 1)),
    }


def top_k_probs(full_probs: torch.Tensor, setup: dict) -> torch.Tensor:
    top_probs = full_probs.gather(1, setup["top_ids"])
    top_probs = top_probs / top_probs.sum(-1, keepdim=True)
    return torch.zeros(
        len(top_probs), setup["vocab_size"], device=full_probs.device
    ).scatter_add(1, setup["columns"], top_probs)


def char_probs(probs: torch.Tensor, setup: dict, conversion: str) -> torch.Tensor:
    if conversion == "path":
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
    return naive_subword_to_char(
        probs,
        [],
        [c[:-1] for c in setup["token_chars"]],
        setup["num_chars"],
        skip_zero=True,
        max_length=setup["length"],
    )


def reinforce_score(
    probs: torch.Tensor, setup: dict, ref: str, samples: int
) -> torch.Tensor:
    sampled = torch.multinomial(probs.detach(), samples, replacement=True)
    rewards = torch.tensor(
        [
            hard_chrf("".join(setup["strings"][c] for c in sample), ref)
            for sample in sampled.T.tolist()
        ],
        device=probs.device,
    )
    log_probs = probs.gather(1, sampled).log().sum(0)
    return ((rewards - rewards.mean()) * log_probs).mean()


def attribution_score(
    method: str, conversions: dict, probs: torch.Tensor, setup: dict, ref: str
) -> torch.Tensor:
    if method in BASELINE_LOSSES:
        return -BASELINE_LOSSES[method](conversions["path"], setup["ref"])
    if method in REINFORCE_SAMPLES:
        return reinforce_score(probs, setup, ref, REINFORCE_SAMPLES[method])
    _, conversion, approx = method.split("_")
    return soft_chrf(conversions[conversion], setup["ref"], approx=cast(APPROX, approx))


def soft_attribution(
    model, tokenizer, prompt_ids, decoded_ids, ref, token_units, times, args
) -> tuple[dict, dict, list[float], list[float]]:
    start_t = clock()
    embeds, out = forward(model, prompt_ids + decoded_ids, attentions=True)
    start = len(prompt_ids) - 1
    end = start + len(decoded_ids)
    logits = out.logits[0, start:end].float()
    path_ids = torch.tensor(decoded_ids, device=model.device)
    nll = (-logits.detach().log_softmax(-1).gather(1, path_ids[:, None])[:, 0]).tolist()
    full_probs = output_probs(logits, tokenizer, args)
    setup = soft_setup(tokenizer, full_probs.detach(), decoded_ids, ref, args)
    probs = top_k_probs(full_probs, setup)
    times["forward"] = clock() - start_t

    conversions = {}
    for conversion in args.conversions:
        start_t = clock()
        conversions[conversion] = char_probs(probs, setup, conversion)
        times[f"conversion_{conversion}"] = clock() - start_t

    attention = torch.stack(out.attentions).detach().float().mean(dim=(0, 2))[0]
    source_tokens = {"attention": attention[start:-1].mean(dim=0).tolist()}
    output_tokens = {}
    logit_grad = []
    soft_methods = [m for m in SOFT_METHODS if m.split("_")[1] in args.conversions]
    for method in soft_methods + BASELINE_METHODS:
        start_t = clock()
        score = attribution_score(method, conversions, probs, setup, ref)
        grad_embeds, grad_probs, grad_logits = torch.autograd.grad(
            score, [embeds, probs, logits], retain_graph=True
        )
        times[f"backward_{method}"] = clock() - start_t
        for suffix, values in gradient_scores(grad_embeds, embeds).items():
            source_tokens[method + suffix] = values
        output_tokens[method] = (
            -grad_probs.gather(1, setup["path"].to(model.device)[:, None])[:, 0]
        ).tolist()
        if method == "soft_path_center":
            logit_grad = grad_logits.norm(dim=-1).tolist()

    start_t = clock()
    positions = soft_position_matches(
        conversions["path"], setup["ref"], approx="center"
    )
    log_score = -torch.log(torch.cat(positions) + args.log_eps).mean()
    (grad_embeds,) = torch.autograd.grad(log_score, embeds, retain_graph=True)
    times["backward_soft_log_path_center"] = clock() - start_t
    for suffix, values in gradient_scores(grad_embeds, embeds).items():
        source_tokens["soft_log_path_center" + suffix] = values
    unmatched = 1 - soft_char_matches(positions, len(conversions["path"])).detach()
    output_tokens["match_path_center"] = [
        chars.mean().item()
        for chars in unmatched.split(
            [len(setup["token_chars"][c]) - 1 for c in setup["path"].tolist()]
        )
    ]

    if args.ig_steps:
        start_t = clock()
        source_tokens["soft_path_center_ig"] = integrated_gradients(
            model,
            embeds,
            token_units,
            lambda all_logits: soft_chrf(
                char_probs(
                    top_k_probs(
                        output_probs(all_logits[0, start:end].float(), tokenizer, args),
                        setup,
                    ),
                    setup,
                    "path",
                ),
                setup["ref"],
                approx="center",
            ),
            args,
        )
        times["ig_soft_path_center"] = clock() - start_t
    return source_tokens, output_tokens, nll, logit_grad


def ce_attribution(
    model, prompt_ids, ref_ids, token_units, times, args
) -> dict[str, list[float]]:
    start = len(prompt_ids) - 1
    targets = torch.tensor(ref_ids, device=model.device)

    def loss_fn(logits: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.cross_entropy(logits[0, start:-1].float(), targets)

    start_t = clock()
    embeds, out = forward(model, prompt_ids + ref_ids, attentions=False)
    (grad,) = torch.autograd.grad(loss_fn(out.logits), embeds)
    times["ce"] = clock() - start_t
    scores = {
        "ce" + suffix: values
        for suffix, values in gradient_scores(grad, embeds).items()
    }
    if args.ig_steps:
        start_t = clock()
        scores["ce_ig"] = integrated_gradients(
            model, embeds, token_units, loss_fn, args
        )
        times["ig_ce"] = clock() - start_t
    return scores


def output_occlusion(words: list[str], ref: str) -> list[float]:
    base = hard_chrf(" ".join(words), ref)
    return [
        (hard_chrf(" ".join(words[:i] + words[i + 1 :]), ref) - base) * 100
        for i in range(len(words))
    ]


def normalize_word(word: str) -> str:
    return re.sub(r"\W", "", word).lower()


def absent_from(words: list[str], ref: str) -> list[float]:
    ref_words = {normalize_word(w) for w in ref.split()}
    return [
        float(bool(normalize_word(w)) and normalize_word(w) not in ref_words)
        for w in words
    ]


def rank_of(scores: list[float], target: int) -> float:
    higher = sum(s > scores[target] for s in scores)
    ties = sum(s == scores[target] for i, s in enumerate(scores) if i != target)
    return 1 + higher + ties / 2


def process_item(
    src, ref, model, tokenizer, nlp, aligner, pool, rng, args
) -> dict | str:
    corrupted = corrupt(nlp(src), pool, args.pos, rng)
    if corrupted is None:
        return "no_candidate"
    text, target_start, original, replacement, pos = corrupted
    units = word_units(nlp(text))
    orig_units = word_units(nlp(src))
    target = unit_at(units, target_start)
    orig_target = unit_at(orig_units, target_start)
    if target is None or orig_target is None:
        return "no_target"

    clean_ids, _ = encode_prompt(tokenizer, src, [])
    prompt_ids, token_units = encode_prompt(tokenizer, text, units)
    clean_hyp = tokenizer.decode(translate(model, tokenizer, clean_ids, args)).strip()
    if args.reference == "clean":
        ref = clean_hyp
    hyp_ids = translate(model, tokenizer, prompt_ids, args)
    ref_ids = tokenizer(ref, add_special_tokens=False)["input_ids"]
    decoded_ids = ref_ids if args.force_decode == "reference" else hyp_ids
    decoded_strings = token_strings(tokenizer, decoded_ids)
    if not hyp_ids or not decoded_ids or "" in decoded_strings:
        return "empty_output"
    hyp = tokenizer.decode(hyp_ids).strip()
    if args.reference == "clean" and hyp == clean_hyp:
        return "unchanged"
    if langid.classify(hyp)[0] != "de" or langid.classify(clean_hyp)[0] != "de":
        return "not_german"
    chrf_corrupted = hard_chrf(hyp, ref) * 100

    times = {}
    try:
        source_tokens, output_tokens, nll, logit_grad = soft_attribution(
            model, tokenizer, prompt_ids, decoded_ids, ref, token_units, times, args
        )
    except ZeroMassError:
        return "zero_mass"
    times["soft_path_center"] = (
        times["forward"] + times["conversion_path"] + times["backward_soft_path_center"]
    )
    source_tokens |= ce_attribution(
        model, prompt_ids, ref_ids, token_units, times, args
    )
    source_scores = aggregate(source_tokens, token_units, len(units))
    source_scores["length"] = unit_scores(
        [1.0] * len(prompt_ids), token_units, len(units)
    )
    source_scores["random"] = [rng.random() for _ in units]

    word_of, words = token_words(decoded_strings)
    word_tokens = list(enumerate(word_of))
    if args.force_decode == "reference":
        output_tokens["ce"] = nll
    output_scores = aggregate(output_tokens, word_tokens, len(words))
    output_scores["length"] = unit_scores([1.0] * len(word_of), word_tokens, len(words))
    if args.force_decode == "translation":
        output_scores["occlusion"] = output_occlusion(words, ref)
        output_scores["absent"] = absent_from(words, ref)
    output_scores["random"] = [rng.random() for _ in words]
    token_prob = [math.exp(-x) for x in nll]
    word_diagnostics = {
        "token_prob": [
            min(p for p, w in zip(token_prob, word_of) if w == i)
            for i in range(len(words))
        ],
        "logit_grad": unit_means(logit_grad, word_tokens, len(words)),
    }
    if not all(
        math.isfinite(v)
        for scores in [*source_scores.values(), *output_scores.values()]
        for v in scores
    ):
        return "nan_scores"

    if args.force_decode == "reference":
        align_words = [src[s:e] for s, e in orig_units]
        align_target = orig_target
    else:
        align_words = [text[s:e] for s, e in units]
        align_target = target
    alignment = aligner.get_word_aligns(align_words, words)["itermax"]
    assert all(t < len(words) for _, t in alignment)
    aligned = sorted({t for s, t in alignment if s == align_target})

    return {
        "src": src,
        "corrupted": text,
        "original": original,
        "replacement": replacement,
        "pos": pos,
        "ref": ref,
        "clean_hyp": clean_hyp,
        "hyp": hyp,
        "chrf_clean": hard_chrf(clean_hyp, ref) * 100,
        "chrf_corrupted": chrf_corrupted,
        "changed": clean_hyp != hyp,
        "decoded": args.force_decode,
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
            "diagnostics": word_diagnostics,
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


def rank_summary(sides: list[dict]) -> dict:
    summary = {"n": len(sides)}
    for method in sides[0]["ranks"] if sides else []:
        ranks = [
            (x["ranks"][method], len(x["scores"]["random"]))
            for x in sides
            if method in x["ranks"]
        ]
        for key, values in [
            ("top1", [float(r == 1) for r, _ in ranks]),
            ("mrr", [1 / r for r, _ in ranks]),
            ("rank", [float(r) for r, _ in ranks]),
            ("rank_norm", [(r - 1) / max(n - 1, 1) for r, n in ranks]),
        ]:
            mean, ci = mean_and_ci(values)
            summary[f"{method}_{key}"] = mean
            summary[f"{method}_{key}_ci"] = ci
    return summary


def saturation(aligned: list[dict]) -> dict:
    summary = {}
    for key in ["token_prob", "logit_grad"]:
        target, other = [], []
        for x in aligned:
            values = x["output"]["diagnostics"][key]
            inside = [values[t] for t in x["output"]["aligned"]]
            outside = [
                v for i, v in enumerate(values) if i not in x["output"]["aligned"]
            ]
            if inside and outside:
                target.append(sum(inside) / len(inside))
                other.append(sum(outside) / len(outside))
        summary[key] = {
            "aligned": mean_and_ci(target),
            "other": mean_and_ci(other),
            "aligned_higher": mean_and_ci(
                [float(a > b) for a, b in zip(target, other)]
            ),
        }
    return summary


def summarize(items: list[dict], skipped: dict, args: argparse.Namespace) -> dict:
    aligned = [x for x in items if x["output"]["ranks"] is not None]
    summary = {
        "config": {
            "force_decode": args.force_decode,
            "reference": args.reference,
            "model": args.model,
            "split": args.split,
            "temperature": args.temperature,
            "ig_steps": args.ig_steps,
            "items": len(items),
            "skipped": skipped,
        },
        "saturation": saturation(aligned),
        "source": {
            subset: rank_summary([x["source"] for x in subset_items])
            for subset, subset_items in [
                ("all", items),
                ("changed", [x for x in items if x["changed"]]),
                ("nouns", [x for x in items if x["pos"] == "NOUN"]),
            ]
        },
        "output": {
            "unaligned": len(items) - len(aligned),
        }
        | {
            subset: rank_summary([x["output"] for x in subset_items])
            for subset, subset_items in [
                ("all", aligned),
                ("nouns", [x for x in aligned if x["pos"] == "NOUN"]),
            ]
        },
        "times": {
            key: mean_and_ci([x["times"][key] for x in items if key in x["times"]])
            for key in sorted({k for x in items for k in x["times"]})
        },
        "primary": primary_comparisons(items, args.force_decode, args),
    }
    return summary


def primary_comparisons(
    items: list[dict], force_decode: str, args: argparse.Namespace
) -> dict:
    primary = {"source": {}, "output": {}}
    for a, b in PRIMARY["source"]:
        pairs = [x["source"]["ranks"] for x in items if b in x["source"]["ranks"]]
        if pairs:
            primary["source"][f"{a}_vs_{b}"] = paired_bootstrap(
                [1 / r[a] for r in pairs], [1 / r[b] for r in pairs], args
            )
    ranks = [x["output"]["ranks"] for x in items if x["output"]["ranks"] is not None]
    for a, b in PRIMARY["output"][force_decode]:
        pairs = [r for r in ranks if b in r]
        if pairs:
            primary["output"][f"{a}_vs_{b}"] = paired_bootstrap(
                [1 / r[a] for r in pairs], [1 / r[b] for r in pairs], args
            )
    if force_decode == "translation":
        taus = [
            cast(
                Any,
                scipy.stats.kendalltau(
                    x["output"]["scores"][AGREEMENT[0]],
                    x["output"]["scores"][AGREEMENT[1]],
                ),
            ).statistic
            for x in items
            if len(x["output"]["words"]) > 1
        ]
        primary["output"]["agreement_kendall_tau"] = {
            "methods": list(AGREEMENT),
            "tau": mean_and_ci([float(t) for t in taus if math.isfinite(t)]),
        }
    return primary


def window(n: int, center: int, size: int) -> tuple[int, int]:
    start = max(0, min(center - size, n - 2 * size - 1))
    return start, min(n, start + 2 * size + 1)


def plot_block(
    ax,
    labels: list[str],
    rows: list[tuple[str, list[float]]],
    title: str,
    center: int,
    size: int,
    targets: list[int],
):
    start, end = window(len(labels), center, size)
    shown = labels[start:end]
    if start > 0:
        shown[0] = "… " + shown[0]
    if end < len(labels):
        shown[-1] = shown[-1] + " …"
    matrix = [
        [max(v, 0) / (max(values) if max(values) > 0 else 1) for v in values[start:end]]
        for _, values in rows
    ]
    ax.imshow(matrix, aspect="auto", cmap="Reds", vmin=0, vmax=1)
    ax.set_xticks(range(len(shown)), shown, rotation=90, fontsize=7)
    ax.set_yticks(range(len(rows)), [name for name, _ in rows], fontsize=7)
    ax.set_title(title, fontsize=8, loc="left", fontweight="bold")
    for target in targets:
        if not start <= target < end:
            continue
        ax.add_patch(
            matplotlib.patches.Rectangle(
                (target - start - 0.5, -0.5),
                1,
                len(rows),
                fill=False,
                edgecolor="blue",
                linewidth=2,
            )
        )
        label = ax.get_xticklabels()[target - start]
        label.set_color("blue")
        label.set_fontweight("bold")


def method_rows(side: dict, methods: list[str]) -> list[tuple[str, list[float]]]:
    n = len(side["scores"]["random"])
    return [
        (
            METHOD_LABELS[m]
            + (f", rank {side['ranks'][m]:g}/{n}" if side["ranks"] else ""),
            side["scores"][m],
        )
        for m in methods
        if m in side["scores"]
    ]


def plot_examples(items: list[dict], args: argparse.Namespace):
    examples = sorted(
        (x for x in items if x["changed"]), key=lambda x: len(x["source"]["units"])
    )[: args.examples]
    if not examples:
        return
    plt.rcParams["font.family"] = "serif"
    output_window = round(1.5 * args.example_window)
    fig = plt.figure(
        figsize=((2 * output_window + 1) * 0.3 + 3, 4.2 * len(examples)),
        layout="constrained",
    )
    subfigs = fig.subfigures(len(examples), 1, squeeze=False)[:, 0]
    for i, (subfig, x) in enumerate(zip(subfigs, examples)):
        subfig.set_facecolor("0.94" if i % 2 == 0 else "white")
        subfig.suptitle(
            f"Example {i + 1}: {x['original']} → {x['replacement']}",
            fontsize=9,
            fontweight="bold",
            x=0.01,
            ha="left",
        )
        ax_source, ax_output = subfig.subplots(2, 1, height_ratios=[1, 1])
        source, output = x["source"], x["output"]
        plot_block(
            ax_source,
            source["units"],
            method_rows(source, ["soft_log_path_center", "soft_path_center", "ce"]),
            "Source (English)",
            source["target"],
            args.example_window,
            [source["target"]],
        )
        words = output["words"]
        plot_block(
            ax_output,
            words,
            method_rows(
                output, ["match_path_center", "soft_path_center", "ce", "occlusion"]
            ),
            f"{x['decoded'].capitalize()} (German), force-decoded",
            output["aligned"][0]
            if output["aligned"]
            else round(source["target"] / len(source["units"]) * len(words)),
            output_window,
            output["aligned"],
        )
    for ext in ["svg", "pdf"]:
        fig.savefig(os.path.join(args.out_dir, f"examples.{ext}"))
    plt.show()


def main(args: argparse.Namespace):
    os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")
    if args.from_items:
        with open(os.path.join(args.out_dir, "items.json")) as f:
            items = json.load(f)
        with open(os.path.join(args.out_dir, "summary.json")) as f:
            summary = json.load(f)
        summary["primary"] = primary_comparisons(
            items, summary["config"]["force_decode"], args
        )
        with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        plot_examples(items, args)
        return

    data = load_data(args)
    langid.set_languages(["de", "en"])
    nlp = spacy.load("en_core_web_sm")
    pool = build_pool(list(nlp.pipe(src for src, _ in data)), args.pos)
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
    for src, ref in tqdm.tqdm(data):
        result = process_item(src, ref, model, tokenizer, nlp, aligner, pool, rng, args)
        if isinstance(result, str):
            skipped[result] += 1
        else:
            items.append(result)

    os.makedirs(args.out_dir, exist_ok=True)
    summary = summarize(items, dict(skipped), args)
    for name, content in [("summary", summary), ("items", items)]:
        with open(os.path.join(args.out_dir, f"{name}.json"), "w") as f:
            json.dump(content, f, indent=2, ensure_ascii=False)
    plot_examples(items, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=int, default=200)
    parser.add_argument("--model", default="google/gemma-3-1b-it")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument(
        "--force-decode", choices=["translation", "reference"], default="translation"
    )
    parser.add_argument("--reference", default="human")
    parser.add_argument(
        "--conversions", nargs="+", choices=list(CONVERSIONS), default=list(CONVERSIONS)
    )
    parser.add_argument("--split", choices=["eval", "tune"], default="eval")
    parser.add_argument("--tune-size", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--ig-steps", type=int, default=16)
    parser.add_argument("--log-eps", type=float, default=1e-3)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--pos", nargs="+", default=["NOUN", "VERB"])
    parser.add_argument("--min-words", type=int, default=10)
    parser.add_argument("--max-words", type=int, default=60)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--examples", type=int, default=4)
    parser.add_argument("--example-window", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out-dir", default="computed/toy_outputs/12c")
    parser.add_argument("--from-items", action="store_true")
    main(parser.parse_args())
