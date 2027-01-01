"""
eval_coherence.py - Domain-agnostic long-range coherence & repetition evaluation for DyadicConceptLM.

Also supports --blind_bundle mode to strip arm names, assign random UUIDs, shuffle,
and write blind_bundle.json + blind_key.json for unbiased grading.
"""
import argparse
import json
import math
import os
import random
import uuid

import numpy as np
import torch

from model import DyadicConceptConfig, DyadicConceptLM
from tokenizer import FastBPE, load_or_build_dataset


def ngram_metrics(token_ids):
    n = len(token_ids)
    if n >= 4:
        ng4 = [tuple(token_ids[i:i + 4]) for i in range(n - 3)]
        rep4 = 1.0 - (len(set(ng4)) / len(ng4))
    else:
        rep4 = 0.0
    if n >= 2:
        ng2 = [tuple(token_ids[i:i + 2]) for i in range(n - 1)]
        dist2 = len(set(ng2)) / len(ng2)
    else:
        dist2 = 0.0
    return rep4, dist2


def create_blind_bundle(paths, blind_out: str, key_out: str, seed: int = 42):
    items = []
    key = {}
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        arm = data.get("arm", os.path.basename(path))
        for s in data.get("samples", []):
            uid = str(uuid.uuid4())
            items.append({
                "blind_id": uid,
                "prompt_id": s["prompt_id"],
                "prompt": s["prompt"],
                "generated": s["generated"],
            })
            key[uid] = {
                "arm": arm,
                "prompt_id": s["prompt_id"],
                "source_file": path,
            }
    rng = random.Random(seed)
    rng.shuffle(items)
    with open(blind_out, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)
    with open(key_out, "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2)
    print(f"Wrote {len(items)} blind items -> {blind_out} (key -> {key_out})", flush=True)


def main():
    p = argparse.ArgumentParser(description="Evaluate DyadicConceptLM coherence and repetition")
    p.add_argument("--data", type=str, default="input.txt")
    p.add_argument("--tokenizer", type=str, default="tokenizer_input_4096.json")
    p.add_argument("--checkpoint", type=str, default="")
    p.add_argument("--arm", type=str, default="baseline")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_prompts", type=int, default=12)
    p.add_argument("--prompt_tokens", type=int, default=640)
    p.add_argument("--gen_tokens", type=int, default=512)
    p.add_argument("--use_immune_refractory", action="store_true")
    p.add_argument("--stride_ratio", type=float, default=0.5)
    p.add_argument("--min_p", type=float, default=0.0)
    p.add_argument("--contrastive_alpha", type=float, default=0.0)
    p.add_argument("--contrastive_short_window", type=int, default=32)
    p.add_argument("--best_of_n", type=int, default=1)
    p.add_argument("--lookahead_chunk", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.65)
    p.add_argument("--top_k", type=int, default=40)
    p.add_argument("--repetition_penalty", type=float, default=1.08)
    p.add_argument("--max_chains", type=int, default=64)
    p.add_argument("--out", type=str, default="eval_coherence.json")
    p.add_argument("--blind_bundle", nargs="+", default=None, help="List of eval_*.json files to bundle blindly")
    p.add_argument("--blind_out", type=str, default="blind_bundle.json")
    p.add_argument("--blind_key_out", type=str, default="blind_key.json")
    args = p.parse_args()

    if args.blind_bundle:
        create_blind_bundle(args.blind_bundle, args.blind_out, args.blind_key_out, seed=args.seed)
        return

    if not args.checkpoint:
        raise ValueError("--checkpoint is required unless --blind_bundle is specified")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    bpe = FastBPE.load(args.tokenizer)
    cache_dir = os.path.dirname(args.tokenizer) or "."
    _, tokens = load_or_build_dataset(args.data, bpe.vocab_size, cache_dir=cache_dir, retrain=False)
    data = torch.tensor(tokens, dtype=torch.int64)
    split = int(len(data) * 0.90)
    train_t, val_t = data[:split], data[split:]

    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = DyadicConceptConfig.from_dict(ck["config"])
    model = DyadicConceptLM(cfg).to(device).eval()
    model.load_state_dict(ck["model_state"], strict=False)
    model.l2_scale = 1.0

    val_chain_ce = model.eval_chain(val_t, block=cfg.block_size, bsz=2, chain=4, max_chains=args.max_chains, device=device)["ce"]
    val_tail_ce = model.eval_chain(val_t[len(val_t) // 2:], block=cfg.block_size, bsz=2, chain=4, max_chains=args.max_chains, device=device)["ce"]
    train_ce = model.eval_chain(train_t, block=cfg.block_size, bsz=2, chain=4, max_chains=args.max_chains, device=device)["ce"]
    gen_gap_excess = max(0.0, val_tail_ce - train_ce)

    eval_toks = min(len(val_t) - 1, args.max_chains * cfg.block_size * 4)
    val_bytes = len(bpe.decode(val_t[:eval_toks].tolist()).encode("utf-8"))
    bytes_per_tok = val_bytes / max(1, eval_toks)
    val_bpb = val_chain_ce / (math.log(2.0) * max(1e-9, bytes_per_tok))

    rng = torch.Generator(device="cpu").manual_seed(args.seed)
    max_start = max(1, len(val_t) - args.prompt_tokens - 1)
    starts = torch.randint(0, max_start, (args.n_prompts,), generator=rng).tolist()

    samples = []
    rep4_list, dist2_list = [], []
    use_amp = (device == "cuda") and torch.cuda.is_bf16_supported()

    for i, s in enumerate(starts):
        p_ids = val_t[s:s + args.prompt_tokens].unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model.generate(
                p_ids,
                max_new_tokens=args.gen_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                repetition_penalty=args.repetition_penalty,
                use_immune_refractory=args.use_immune_refractory,
                stride_ratio=args.stride_ratio,
                min_p=args.min_p,
                contrastive_alpha=args.contrastive_alpha,
                contrastive_short_window=args.contrastive_short_window,
                best_of_n=args.best_of_n,
                lookahead_chunk=args.lookahead_chunk,
            )
        gen_ids = out[0, args.prompt_tokens:].tolist()
        rep4, dist2 = ngram_metrics(gen_ids)
        rep4_list.append(rep4)
        dist2_list.append(dist2)
        samples.append({
            "prompt_id": i,
            "prompt": bpe.decode(p_ids[0].tolist()),
            "generated": bpe.decode(gen_ids),
            "rep_4gram_rate": round(rep4, 6),
            "distinct_2": round(dist2, 6),
        })

    rep_4gram_rate = float(np.mean(rep4_list)) if rep4_list else 0.0
    distinct_2 = float(np.mean(dist2_list)) if dist2_list else 0.0
    peak_vram_gb = (torch.cuda.max_memory_allocated() / 2**30) if device == "cuda" else 0.0

    result = {
        "arm": args.arm,
        "seed": args.seed,
        "checkpoint": args.checkpoint,
        "use_immune_refractory": args.use_immune_refractory,
        "stride_ratio": args.stride_ratio,
        "metrics": {
            "val_chain_ce": round(val_chain_ce, 6),
            "val_bpb": round(val_bpb, 6),
            "bytes_per_tok": round(bytes_per_tok, 4),
            "val_tail_ce": round(val_tail_ce, 6),
            "train_ce": round(train_ce, 6),
            "gen_gap_excess": round(gen_gap_excess, 6),
            "rep_4gram_rate": round(rep_4gram_rate, 6),
            "distinct_2": round(distinct_2, 6),
            "peak_vram_gb": round(peak_vram_gb, 4),
        },
        "samples": samples,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"METRIC val_chain_ce={val_chain_ce:.6f}", flush=True)
    print(f"METRIC val_bpb={val_bpb:.6f}", flush=True)
    print(f"METRIC gen_gap_excess={gen_gap_excess:.6f}", flush=True)
    print(f"METRIC rep_4gram_rate={rep_4gram_rate:.6f}", flush=True)
    print(f"METRIC distinct_2={distinct_2:.6f}", flush=True)
    print(f"METRIC peak_vram_gb={peak_vram_gb:.4f}", flush=True)


if __name__ == "__main__":
    main()
