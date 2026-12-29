"""
tokenizer.py - Fast Lossless BPE Tokenizer (Rust `tokenizers` with pure-Python fallback).
"""
import json
import os
import re
import time
from collections import Counter

import numpy as np
import torch


class FastBPE:
    def __init__(self, backend: str, obj):
        self.backend = backend
        self.obj = obj

    @property
    def vocab_size(self) -> int:
        if self.backend == "hf":
            return self.obj.get_vocab_size()
        return len(self.obj["id_to_tok"])

    def encode(self, text: str) -> np.ndarray:
        if self.backend == "hf":
            ids = []
            chunk = 2_000_000
            for s in range(0, len(text), chunk):
                ids.extend(self.obj.encode(text[s:s + chunk]).ids)
            return np.array(ids, dtype=np.int64)

        tok_to_id = self.obj["tok_to_id"]
        merges_rank = self.obj["merges_rank"]
        chunks = re.findall(r" ?[^\s]+|\s+", text)
        cache = {}
        out = []
        for ch in chunks:
            cached = cache.get(ch)
            if cached is None:
                syms = list(ch)
                while len(syms) > 1:
                    best_i, best_r = -1, 10**9
                    for i in range(len(syms) - 1):
                        r = merges_rank.get((syms[i], syms[i + 1]))
                        if r is not None and r < best_r:
                            best_r, best_i = r, i
                    if best_i == -1:
                        break
                    syms[best_i:best_i + 2] = [syms[best_i] + syms[best_i + 1]]
                cached = [tok_to_id.get(s, 0) for s in syms]
                cache[ch] = cached
            out.extend(cached)
        return np.array(out, dtype=np.int64)

    def decode(self, ids) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        if self.backend == "hf":
            return self.obj.decode(ids, skip_special_tokens=False)
        id_to_tok = self.obj["id_to_tok"]
        return "".join(id_to_tok[i] if 0 <= i < len(id_to_tok) else "" for i in ids)

    def save(self, path: str):
        if self.backend == "hf":
            self.obj.save(path)
        else:
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"backend": "py", **self.obj}, f)

    @classmethod
    def load(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("backend") == "py":
            meta["merges_rank"] = {tuple(m): i for i, m in enumerate(meta["merges"])}
            return cls("py", meta)
        from tokenizers import Tokenizer
        return cls("hf", Tokenizer.from_file(path))


def train_fast_bpe(text: str, vocab_size: int = 4096) -> FastBPE:
    t0 = time.time()
    sample = text[:20_000_000]
    try:
        from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, show_progress=False)
        tok.train_from_iterator([sample[i:i + 1_000_000] for i in range(0, len(sample), 1_000_000)], trainer)
        print(f"Trained Rust ByteLevel BPE (vocab={tok.get_vocab_size()}) in {time.time()-t0:.1f}s", flush=True)
        return FastBPE("hf", tok)
    except ImportError:
        print("`tokenizers` not installed; using Python BPE fallback...", flush=True)

    words = re.findall(r" ?[^\s]+|\s+", sample)
    word_freqs = Counter(words)
    items = [(tuple(w), f) for w, f in word_freqs.most_common(80_000)]

    chars = sorted(set(sample))
    id_to_tok = list(chars)
    tok_to_id = {c: i for i, c in enumerate(id_to_tok)}
    merges = []

    while len(id_to_tok) < vocab_size:
        pair_counts = Counter()
        for syms, freq in items:
            for i in range(len(syms) - 1):
                pair_counts[(syms[i], syms[i + 1])] += freq
        if not pair_counts:
            break
        best_pair, best_cnt = pair_counts.most_common(1)[0]
        if best_cnt < 2:
            break
        a, b = best_pair
        ab = a + b
        if ab not in tok_to_id:
            tok_to_id[ab] = len(id_to_tok)
            id_to_tok.append(ab)
        merges.append([a, b])

        new_items = []
        for syms, freq in items:
            if len(syms) < 2 or a not in syms:
                new_items.append((syms, freq))
                continue
            out, i, n = [], 0, len(syms)
            while i < n:
                if i + 1 < n and syms[i] == a and syms[i + 1] == b:
                    out.append(ab)
                    i += 2
                else:
                    out.append(syms[i])
                    i += 1
            new_items.append((tuple(out), freq))
        items = new_items

    merges_rank = {(m[0], m[1]): i for i, m in enumerate(merges)}
    print(f"Trained Python BPE (vocab={len(id_to_tok)}, merges={len(merges)}) in {time.time()-t0:.1f}s", flush=True)
    return FastBPE("py", {"id_to_tok": id_to_tok, "tok_to_id": tok_to_id,
                          "merges": merges, "merges_rank": merges_rank})


def load_or_build_dataset(input_path: str, vocab_size: int = 4096, cache_dir: str = ".", retrain: bool = False):
    tok_path = os.path.join(cache_dir, f"tokenizer_input_{vocab_size}.json")
    npy_path = os.path.join(cache_dir, f"tokens_input_{vocab_size}.npy")

    if not retrain and os.path.exists(tok_path) and os.path.exists(npy_path):
        print(f"Loading cached tokenizer & tokens from {npy_path}...", flush=True)
        return FastBPE.load(tok_path), np.load(npy_path)

    print(f"Reading {input_path}...", flush=True)
    with open(input_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    print(f"Loaded {len(text):,} chars ({len(text)/1e6:.1f} MB)", flush=True)

    bpe = train_fast_bpe(text, vocab_size=vocab_size)
    bpe.save(tok_path)

    t0 = time.time()
    tokens = bpe.encode(text)
    np.save(npy_path, tokens)
    print(f"Encoded {len(tokens):,} tokens in {time.time()-t0:.1f}s ({len(text)/len(tokens):.2f} chars/tok)", flush=True)
    return bpe, tokens
