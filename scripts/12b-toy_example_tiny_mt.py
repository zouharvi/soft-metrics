import argparse
import copy
import html
import io
import json
import math
import multiprocessing
import os
import random
import re
import statistics
import tarfile
import time

import requests
import torch
import tqdm
from tokenizers import (
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    trainers,
)

from soft_metrics.compute import (
    hard_bleu,
    hard_chrf,
    hard_rouge,
    soft_chrf,
    soft_matches,
)
from soft_metrics.compute_others import casas_loss, wang_loss, zhukov_loss
from soft_metrics.subword_to_char_seqs import (
    path_char_probs,
    path_positions,
    path_tables,
)
from soft_metrics.utils import mean_and_ci

URL = "http://dl.fbaipublicfiles.com/fairseq/data/iwslt14/de-en.tgz"
TEST_SETS = [
    "IWSLT14.TED.dev2010",
    "IWSLT14.TED.tst2010",
    "IWSLT14.TED.tst2011",
    "IWSLT14.TED.tst2012",
    "IWSLT14.TEDX.dev2012",
]
SPECIALS = ["<pad>", "<s>", "</s>", "<unk>"]
PAD, BOS, EOS, UNK = 0, 1, 2, 3
BLOCKED = [PAD, BOS, UNK]
REINFORCE_REWARDS = {
    "reinforce_chrf": hard_chrf,
    "reinforce_bleu": hard_bleu,
    "reinforce_rouge": hard_rouge,
}


def token_tensors(
    probs: torch.Tensor, batch: dict
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mask = batch["tgt_out"] != PAD
    ref = torch.nn.functional.one_hot(batch["tgt_out"], probs.shape[-1]).float()
    return probs * mask[..., None], ref * mask[..., None], mask.sum(1)


def soft_bleu_loss(probs: torch.Tensor, batch: dict) -> torch.Tensor:
    hyp, ref, lengths = token_tensors(probs, batch)
    orders = torch.arange(1, 5, device=hyp.device)
    matches = torch.stack(
        soft_matches(hyp, ref, 4, True, hyp_lengths=lengths, ref_lengths=lengths),
        dim=1,
    )
    denominators = (lengths[:, None] - orders + 2).clamp(min=1)
    valid = lengths[:, None] >= orders
    log_precisions = ((matches + 1) / denominators).add(1e-8).log() * valid
    return -(log_precisions.sum(1) / valid.sum(1)).exp().mean()


def soft_rouge_loss(probs: torch.Tensor, batch: dict) -> torch.Tensor:
    hyp, ref, lengths = token_tensors(probs, batch)
    matches = soft_matches(hyp, ref, 1, True, hyp_lengths=lengths, ref_lengths=lengths)
    return -(matches[0] / lengths).mean()


BATCHED_LOSSES = {"soft_bleu": soft_bleu_loss, "soft_rouge": soft_rouge_loss}
BASELINE_LOSSES = {
    "zhukov": lambda hyp, ref: zhukov_loss(hyp, ref, smooth=True),
    "casas": casas_loss,
    "wang": wang_loss,
}


def reward(task: tuple[str, list[int] | str, list[int] | str]) -> float:
    loss, hyp, ref = task
    if loss == "reinforce_chrf":
        return hard_chrf(hyp, ref)
    return REINFORCE_REWARDS[loss](hyp, ref, tokenize=False)


def read_segments(text: str) -> list[str]:
    return [
        html.unescape(s.strip())
        for s in re.findall(r"<seg[^>]*>(.*?)</seg>", text, flags=re.S)
    ]


def get_iwslt14() -> dict[str, list[list[str]]]:
    path = "data/iwslt14.json"
    if not os.path.exists(path):
        os.makedirs("data", exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(requests.get(URL).content)) as archive:
            files = {
                os.path.basename(m.name): (archive.extractfile(m) or io.BytesIO())
                .read()
                .decode()
                for m in archive.getmembers()
                if m.isfile()
            }
        train_en = files["train.tags.de-en.en"].splitlines()
        train_de = files["train.tags.de-en.de"].splitlines()
        pairs = [
            [html.unescape(en.strip()), html.unescape(de.strip())]
            for en, de in zip(train_en, train_de)
            if not en.strip().startswith("<")
            and not de.strip().startswith("<")
            and en.strip()
            and de.strip()
        ]
        data = {
            "train": [p for i, p in enumerate(pairs) if (i + 1) % 23 != 0],
            "valid": [p for i, p in enumerate(pairs) if (i + 1) % 23 == 0],
            "test": [
                [en, de]
                for name in TEST_SETS
                for en, de in zip(
                    read_segments(files[f"{name}.de-en.en.xml"]),
                    read_segments(files[f"{name}.de-en.de.xml"]),
                )
            ],
        }
        with open(path, "w") as f:
            json.dump(data, f, ensure_ascii=False)
    with open(path) as f:
        return json.load(f)


def train_tokenizer(texts: list[str], vocab_size: int) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
    tokenizer.decoder = decoders.Metaspace()
    tokenizer.train_from_iterator(
        texts, trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIALS)
    )
    return tokenizer


def character_tables(tokenizer: Tokenizer, device: str) -> tuple[dict, int, int, int]:
    strings = [
        "" if i < len(SPECIALS) else (tokenizer.id_to_token(i) or "").replace("▁", " ")
        for i in range(tokenizer.get_vocab_size())
    ]
    chars = sorted(set("".join(strings)))
    char_ids = {c: i for i, c in enumerate(chars)}
    end_of_token = len(chars)
    token_chars = [[char_ids[c] for c in s] + [end_of_token] for s in strings]
    tables = path_tables(token_chars, len(chars) + 1, device)
    return tables, len(chars) + 1, end_of_token, char_ids[" "]


def encode(
    pairs: list[list[str]],
    tokenizer: Tokenizer,
    tables: dict,
    end_of_token: int,
    space: int,
    max_len: int | None,
) -> list:
    examples = []
    for en, de in pairs:
        src = tokenizer.encode(en).ids + [EOS]
        path = tokenizer.encode(de).ids
        kept = [
            (position, prefix, char)
            for position, prefix, char in zip(
                *path_positions(path, tables),
                [c for t in path for c in tables["token_characters"][t]],
            )
            if char != end_of_token
        ]
        if kept and kept[0][2] == space:
            kept = kept[1:]
        positions, prefixes, chars = (
            (list(x) for x in zip(*kept)) if kept else ([], [], [])
        )
        if max_len is None or (
            len(src) <= max_len and len(path) + 1 <= max_len and chars
        ):
            examples.append(
                {
                    "src": src,
                    "tgt": [BOS, *path, EOS],
                    "positions": positions,
                    "prefixes": prefixes,
                    "chars": chars,
                    "en": en,
                    "de": de,
                }
            )
    return examples


def make_batches(
    examples: list, max_tokens: int, rng: random.Random | None
) -> list[list]:
    order = sorted(
        range(len(examples)),
        key=lambda i: len(examples[i]["tgt"]) + (rng.random() if rng else 0),
    )
    batches, batch, longest = [], [], 0
    for i in order:
        longest = max(longest, len(examples[i]["tgt"]), len(examples[i]["src"]))
        if batch and (len(batch) + 1) * longest > max_tokens:
            batches.append(batch)
            batch, longest = [], max(len(examples[i]["tgt"]), len(examples[i]["src"]))
        batch.append(examples[i])
    if batch:
        batches.append(batch)
    if rng:
        rng.shuffle(batches)
    return batches


def pad(sequences: list[list[int]], device: str) -> torch.Tensor:
    width = max(len(s) for s in sequences)
    return torch.tensor(
        [s + [PAD] * (width - len(s)) for s in sequences], device=device
    )


def collate(batch: list, device: str) -> dict:
    tgt = pad([x["tgt"] for x in batch], device)
    width = tgt.shape[1] - 1
    return {
        "src": pad([x["src"] for x in batch], device),
        "tgt_in": tgt[:, :-1],
        "tgt_out": tgt[:, 1:],
        "positions": torch.tensor(
            [b * width + p for b, x in enumerate(batch) for p in x["positions"]],
            device=device,
        ),
        "prefixes": torch.tensor(
            [p for x in batch for p in x["prefixes"]], device=device
        ),
        "chars": torch.tensor([c for x in batch for c in x["chars"]], device=device),
        "lengths": [len(x["chars"]) for x in batch],
        "refs": [x["de"] for x in batch],
        "ref_tokens": [x["tgt"][1:] for x in batch],
    }


def sinusoids(length: int, dim: int) -> torch.Tensor:
    position = torch.arange(length)[:, None]
    frequency = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
    table = torch.zeros(length, dim)
    table[:, 0::2] = torch.sin(position * frequency)
    table[:, 1::2] = torch.cos(position * frequency)
    return table


class Translator(torch.nn.Module):
    positions: torch.Tensor

    def __init__(self, vocab_size: int, args):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, args.dim, padding_idx=PAD)
        torch.nn.init.normal_(self.embed.weight, std=args.dim**-0.5)
        with torch.no_grad():
            self.embed.weight[PAD].zero_()
        self.transformer = torch.nn.Transformer(
            args.dim,
            args.heads,
            args.layers,
            args.layers,
            args.ffn,
            args.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.dropout = torch.nn.Dropout(args.dropout)
        self.scale = math.sqrt(args.dim)
        self.register_buffer("positions", sinusoids(1024, args.dim))

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        return self.dropout(
            self.embed(ids) * self.scale + self.positions[: ids.shape[1]]
        )

    def embed_soft(self, probs: torch.Tensor) -> torch.Tensor:
        return self.dropout(
            probs @ self.embed.weight * self.scale + self.positions[: probs.shape[1]]
        )

    def encode(self, src: torch.Tensor) -> torch.Tensor:
        return self.transformer.encoder(
            self.embed_tokens(src), src_key_padding_mask=src == PAD
        )

    def decode_embedded(
        self,
        memory: torch.Tensor,
        src: torch.Tensor,
        embedded: torch.Tensor,
        padding: torch.Tensor,
    ) -> torch.Tensor:
        mask = torch.nn.Transformer.generate_square_subsequent_mask(
            embedded.shape[1], device=embedded.device
        )
        out = self.transformer.decoder(
            embedded,
            memory,
            tgt_mask=mask,
            tgt_is_causal=True,
            tgt_key_padding_mask=padding,
            memory_key_padding_mask=src == PAD,
        )
        return out @ self.embed.weight.T

    def decode(
        self, memory: torch.Tensor, src: torch.Tensor, tgt_in: torch.Tensor
    ) -> torch.Tensor:
        return self.decode_embedded(
            memory, src, self.embed_tokens(tgt_in), tgt_in == PAD
        )

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(src), src, tgt_in)


def mask_blocked(logits: torch.Tensor) -> torch.Tensor:
    blocked = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
    blocked[BLOCKED] = True
    return logits.masked_fill(blocked, -math.inf)


def soft_loss(logits: torch.Tensor, batch: dict, tables: dict, num_chars: int):
    probs = mask_blocked(logits.float()).softmax(-1).reshape(-1, logits.shape[-1])
    hyp = path_char_probs(probs, batch["positions"], batch["prefixes"], tables, 1e-9)
    ref = torch.nn.functional.one_hot(batch["chars"], num_chars).float()
    lengths = torch.tensor(batch["lengths"], device=hyp.device)
    scores = soft_chrf(
        torch.nn.utils.rnn.pad_sequence(
            list(hyp.split(batch["lengths"])), batch_first=True
        ),
        torch.nn.utils.rnn.pad_sequence(
            list(ref.split(batch["lengths"])), batch_first=True
        ),
        hyp_lengths=lengths,
        ref_lengths=lengths,
    )
    return 1 - scores.mean()


def reinforce_loss(
    logits: torch.Tensor, batch: dict, tokenizer: Tokenizer, pool, args
) -> torch.Tensor:
    probs = mask_blocked(logits.float()).softmax(-1)
    sentences, width, vocab = probs.shape
    samples = args.reinforce_samples
    sampled = (
        torch.multinomial(probs.detach().reshape(-1, vocab), samples, replacement=True)
        .reshape(sentences, width, samples)
        .permute(0, 2, 1)
    )
    eos = sampled == EOS
    kept = (batch["tgt_out"][:, None] != PAD) & (eos.cumsum(2) - eos.int() == 0)
    log_probs = (
        probs[:, None]
        .expand(-1, samples, -1, -1)
        .gather(3, sampled[..., None])[..., 0]
        .log()
        * kept
    ).sum(2)
    hyps = [
        [t for t, keep in zip(tokens, mask) if keep]
        for tokens, mask in zip(
            sampled.reshape(-1, width).tolist(), kept.reshape(-1, width).tolist()
        )
    ]
    refs = batch["ref_tokens"]
    if args.loss == "reinforce_chrf":
        hyps = tokenizer.decode_batch([[t for t in h if t != EOS] for h in hyps])
        refs = batch["refs"]
    tasks = [(args.loss, hyp, refs[i // samples]) for i, hyp in enumerate(hyps)]
    rewards = torch.tensor(
        pool.map(reward, tasks, chunksize=len(tasks) // (4 * args.reward_workers) + 1),
        device=probs.device,
    ).reshape(sentences, samples)
    return -((rewards - rewards.mean(1, keepdim=True)) * log_probs).mean()


def mixed_loss(ce: torch.Tensor, soft: torch.Tensor, step: int, args) -> torch.Tensor:
    weight = min(1.0, step / max(args.lam_warmup * args.steps, 1))
    return ce + args.lam * weight * soft


def mask_pattern(step: int, args) -> tuple[int, int]:
    patterns = [tuple(map(int, p.split(":"))) for p in args.mask_schedule.split(",")]
    return patterns[min((step - 1) * len(patterns) // args.steps, len(patterns) - 1)]


def soft_decode(
    model: Translator,
    batch: dict,
    pattern: tuple[int, int],
    rng: random.Random,
    args,
) -> torch.Tensor:
    src, tgt_in, tgt_out = batch["src"], batch["tgt_in"], batch["tgt_out"]
    vocab_size = model.embed.num_embeddings
    memory = model.encode(src)
    unmasked, masked = pattern
    shift = rng.randrange(unmasked + masked)
    inputs = [torch.nn.functional.one_hot(tgt_in[:, 0], vocab_size).float()]
    outputs = []
    for t in range(tgt_in.shape[1]):
        if (t + shift) % (unmasked + masked) >= unmasked:
            output = torch.nn.functional.one_hot(tgt_out[:, t], vocab_size).float()
        else:
            logits = model.decode_embedded(
                memory,
                src,
                model.embed_soft(torch.stack(inputs, dim=1)),
                tgt_in[:, : t + 1] == PAD,
            )[:, -1]
            logits = mask_blocked(logits.float())
            output = (
                torch.nn.functional.gumbel_softmax(logits, tau=args.gumbel_tau)
                if args.decode == "gumbel"
                else logits.softmax(-1)
            )
        outputs.append(output)
        inputs.append(output)
    return torch.stack(outputs, dim=1)


def baseline_loss(probs: torch.Tensor, batch: dict, args) -> torch.Tensor:
    return torch.stack(
        [
            BASELINE_LOSSES[args.loss](
                hyp[target != PAD],
                torch.nn.functional.one_hot(
                    target[target != PAD], probs.shape[-1]
                ).float(),
            )
            for hyp, target in zip(probs, batch["tgt_out"])
        ]
    ).mean()


@torch.no_grad()
def translate(model: Translator, examples: list, tokenizer: Tokenizer, args) -> list:
    model.eval()
    hyps = [""] * len(examples)
    index = {id(x): i for i, x in enumerate(examples)}
    for batch in make_batches(examples, args.max_tokens, None):
        src = pad([x["src"] for x in batch], args.device)
        memory = model.encode(src)
        ys = torch.full((len(batch), 1), BOS, device=args.device)
        done = torch.zeros(len(batch), dtype=torch.bool, device=args.device)
        for _ in range(int(src.shape[1] * 1.5) + 10):
            step = mask_blocked(model.decode(memory, src, ys)[:, -1]).argmax(-1)
            ys = torch.cat([ys, torch.where(done, PAD, step)[:, None]], dim=1)
            done |= step == EOS
            if done.all():
                break
        for x, row in zip(batch, ys[:, 1:].tolist()):
            ids = [t for t in row if t != PAD]
            hyps[index[id(x)]] = tokenizer.decode(
                ids[: ids.index(EOS)] if EOS in ids else ids
            )
    model.train()
    return hyps


def save_checkpoint(path: str, checkpoint: dict):
    torch.save(checkpoint, f"{path}.tmp")
    os.replace(f"{path}.tmp", path)


def clock() -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def main(args: argparse.Namespace):
    os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")
    os.makedirs(args.out_dir, exist_ok=True)
    pool = (
        multiprocessing.get_context("fork").Pool(args.reward_workers)
        if args.loss in REINFORCE_REWARDS
        else None
    )
    torch.manual_seed(args.seed)

    data = get_iwslt14()
    train_pairs = (
        random.Random(0).sample(data["train"], k=args.train_size)
        if args.train_size
        else data["train"]
    )
    dev_pairs = random.Random(0).sample(data["valid"], k=args.dev_size)
    test_pairs = data["test"][: args.test_size or None]
    tokenizer = train_tokenizer([t for p in train_pairs for t in p], args.vocab_size)
    tables, num_chars, end_of_token, space = character_tables(tokenizer, args.device)
    train = encode(train_pairs, tokenizer, tables, end_of_token, space, args.max_len)
    dev = encode(dev_pairs, tokenizer, tables, end_of_token, space, None)
    test = encode(test_pairs, tokenizer, tables, end_of_token, space, None)

    model = Translator(tokenizer.get_vocab_size(), args).to(args.device)
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from, map_location=args.device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            min((step + 1) / args.warmup, math.sqrt(args.warmup / (step + 1)))
            if args.warmup
            else 1.0
        ),
    )

    rng = random.Random(args.seed)
    batches = []
    curve, step_times, soft_times = [], [], []
    interval = {"ce": [], "soft": []}
    best_score, best_state, best_step, since_best = -1.0, None, 0, 0
    first_step = 1
    checkpoint_path = os.path.join(args.out_dir, "checkpoint.pt")
    example_ids = {id(x): i for i, x in enumerate(train)}
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        rng.setstate(checkpoint["rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        batches = [[train[i] for i in b] for b in checkpoint["batches"]]
        curve, step_times = checkpoint["curve"], checkpoint["step_times"]
        soft_times = checkpoint["soft_times"]
        best_score, best_state = checkpoint["best_score"], checkpoint["best_state"]
        best_step, since_best = checkpoint["best_step"], checkpoint["since_best"]
        first_step = checkpoint["step"] + 1
    for step in tqdm.tqdm(range(first_step, args.steps + 1)):
        if not batches:
            batches = make_batches(train, args.max_tokens, rng)
        batch = collate(batches.pop(), args.device)
        start_t = clock()
        logits = model(batch["src"], batch["tgt_in"])
        ce = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            batch["tgt_out"].reshape(-1),
            ignore_index=PAD,
            label_smoothing=args.label_smoothing,
        )
        interval["ce"].append(ce.item())
        grad_norms = None
        logging_time = 0.0
        if args.loss == "ce":
            loss = ce
        else:
            soft_start = clock()
            if args.loss in BASELINE_LOSSES:
                probs = (
                    mask_blocked(logits.float()).softmax(-1)
                    if args.decode == "teacher"
                    else soft_decode(model, batch, mask_pattern(step, args), rng, args)
                )
                soft = baseline_loss(probs, batch, args)
            elif args.loss in BATCHED_LOSSES:
                probs = mask_blocked(logits.float()).softmax(-1)
                soft = BATCHED_LOSSES[args.loss](probs, batch)
            elif args.loss in REINFORCE_REWARDS:
                soft = reinforce_loss(logits, batch, tokenizer, pool, args)
            else:
                soft = soft_loss(logits, batch, tables, num_chars)
            soft_times.append(clock() - soft_start)
            interval["soft"].append(soft.item())
            loss = mixed_loss(ce, soft, step, args)
            if args.loss == "mix" and step % args.eval_every == 0:
                logging_start = clock()
                params = [p for p in model.parameters() if p.requires_grad]
                grad_norms = {
                    name: torch.linalg.vector_norm(
                        torch.stack(
                            [
                                torch.linalg.vector_norm(g)
                                for g in torch.autograd.grad(
                                    term,
                                    params,
                                    retain_graph=True,
                                    allow_unused=True,
                                )
                                if g is not None
                            ]
                        )
                    ).item()
                    for name, term in [("ce", ce), ("soft", soft)]
                }
                logging_time = clock() - logging_start
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        optimizer.step()
        scheduler.step()
        step_times.append(clock() - start_t - logging_time)

        if step % args.eval_every == 0 or step == args.steps:
            hyps = translate(model, dev, tokenizer, args)
            dev_bleu = statistics.mean(
                hard_bleu(h, x["de"]) * 100 for h, x in zip(hyps, dev)
            )
            curve.append(
                {
                    "step": step,
                    "train_ce": mean_and_ci(interval["ce"])[0],
                    "train_soft": mean_and_ci(interval["soft"])[0]
                    if interval["soft"]
                    else None,
                    "grad_norms": grad_norms,
                    "dev_bleu": dev_bleu,
                }
            )
            interval = {"ce": [], "soft": []}
            if dev_bleu > best_score:
                best_score, best_step, since_best = dev_bleu, step, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                since_best += 1
            if since_best >= args.patience and step >= args.min_steps:
                break
            save_checkpoint(
                checkpoint_path,
                {
                    "step": step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "rng": rng.getstate(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available()
                    else None,
                    "batches": [[example_ids[id(x)] for x in b] for b in batches],
                    "curve": curve,
                    "step_times": step_times,
                    "soft_times": soft_times,
                    "best_score": best_score,
                    "best_state": best_state,
                    "best_step": best_step,
                    "since_best": since_best,
                },
            )

    model.load_state_dict(best_state)
    if args.save_model:
        torch.save(model.state_dict(), args.save_model)
    hyps = translate(model, test, tokenizer, args)
    refs = [x["de"] for x in test]
    results = {
        "config": vars(args),
        "data": {"train": len(train), "dev": len(dev), "test": len(test)},
        "curve": curve,
        "best_step": best_step,
        "last_step": curve[-1]["step"] if curve else 0,
        "test": {
            name: statistics.mean(metric(h, r) * 100 for h, r in zip(hyps, refs))
            for name, metric in [
                ("chrf", hard_chrf),
                ("bleu", hard_bleu),
                ("rouge", hard_rouge),
            ]
        },
        "times": {
            "step": mean_and_ci(step_times),
            "soft_loss_forward": mean_and_ci(soft_times) if soft_times else None,
            "total_training": sum(step_times),
        },
    }
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.out_dir, "outputs.jsonl"), "w") as f:
        for x, h in zip(test, hyps):
            f.write(
                json.dumps(
                    {"src": x["en"], "mt": h, "ref": x["de"]}, ensure_ascii=False
                )
                + "\n"
            )
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--loss",
        choices=["ce", "mix", *BASELINE_LOSSES, *BATCHED_LOSSES, *REINFORCE_REWARDS],
        default="mix",
    )
    parser.add_argument(
        "--decode", choices=["teacher", "soft", "gumbel"], default="teacher"
    )
    parser.add_argument("--mask-schedule", default="1:0")
    parser.add_argument("--gumbel-tau", type=float, default=1.0)
    parser.add_argument("--init-from", default=None)
    parser.add_argument("--save-model", default=None)
    parser.add_argument("--lam", type=float, default=3.0)
    parser.add_argument("--lam-warmup", type=float, default=0.1)
    parser.add_argument("--reinforce-samples", type=int, default=10)
    parser.add_argument(
        "--reward-workers", type=int, default=len(os.sched_getaffinity(0))
    )
    parser.add_argument("--train-size", type=int, default=0)
    parser.add_argument("--dev-size", type=int, default=1000)
    parser.add_argument("--test-size", type=int, default=0)
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--ffn", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup", type=int, default=4000)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=60_000)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-steps", type=int, default=15_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    if args.decode != "teacher" and args.loss not in BASELINE_LOSSES:
        parser.error("--decode only applies to the Zhukov, Casas and Wang losses")
    main(args)
