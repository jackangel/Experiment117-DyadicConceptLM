"""
train.py - Train DyadicConceptLM on a plain-text corpus (e.g. input.txt).

Supports fixed-step cosine schedule (--steps > 0) or indefinite training with
EMA-smoothed validation patience (--steps 0 --patience 6).
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import DyadicConceptConfig, DyadicConceptLM
from tokenizer import load_or_build_dataset


def get_contiguous_chain_batch(data_t: torch.Tensor, block: int, bsz: int, chain: int,
                               device: str, rng: torch.Generator):
    span = block * chain + 1
    starts = torch.randint(0, len(data_t) - span, (bsz,), generator=rng)
    offsets = torch.arange(span)
    seqs = data_t[starts.unsqueeze(1) + offsets.unsqueeze(0)]
    xb = seqs[:, :-1].view(bsz, chain, block).transpose(0, 1).contiguous().to(device)
    yb = seqs[:, 1:].view(bsz, chain, block).transpose(0, 1).contiguous().to(device)
    return xb, yb


def make_bert_batch(x: torch.Tensor, n_chunks: int, vocab_size: int,
                    mask_prob: float, chunk_mask_prob: float, rng: torch.Generator):
    B, T = x.shape
    ck = -(-T // n_chunks)
    device = x.device

    chunk_mask = torch.zeros(B, n_chunks, dtype=torch.bool)
    if chunk_mask_prob > 0.0:
        n_mask_chunks = max(1, min(n_chunks - 1, round(n_chunks * chunk_mask_prob)))
        for b in range(B):
            perm = torch.randperm(n_chunks, generator=rng)[:n_mask_chunks]
            chunk_mask[b, perm] = True
    chunk_mask = chunk_mask.to(device)
    chunk_tok_mask = chunk_mask.unsqueeze(-1).expand(B, n_chunks, ck).reshape(B, n_chunks * ck)[:, :T]

    u_tok = torch.rand((B, T), generator=rng).to(device)
    tok_mask = (u_tok < mask_prob) & (~chunk_tok_mask)
    all_mask = chunk_tok_mask | tok_mask
    for b in range(B):
        if not all_mask[b].any():
            all_mask[b, int(torch.randint(0, T, (1,), generator=rng).item())] = True

    u_corr = torch.rand((B, T), generator=rng).to(device)
    use_mask_emb = all_mask & (u_corr < 0.90)
    use_rand_tok = all_mask & (u_corr >= 0.90)
    rand_toks = torch.randint(0, vocab_size, (B, T), generator=rng).to(device)
    x_corrupt = torch.where(use_rand_tok, rand_toks, x)

    bert_targets = x.clone()
    bert_targets[~all_mask] = -100

    x_pad_len = n_chunks * ck - T
    if x_pad_len > 0:
        x_chunks = F.pad(x, (0, x_pad_len), value=0).view(B, n_chunks, ck)
        valid = torch.ones(B, n_chunks, ck, device=device, dtype=torch.float32)
        valid[:, -1, ck - x_pad_len:] = 0.0
    else:
        x_chunks = x.view(B, n_chunks, ck)
        valid = torch.ones(B, n_chunks, ck, device=device, dtype=torch.float32)

    bow = torch.zeros(B, n_chunks, vocab_size, device=device, dtype=torch.float32)
    bow.scatter_add_(2, x_chunks, valid)
    bow = bow / valid.sum(dim=-1, keepdim=True).clamp(min=1.0)
    return x_corrupt, use_mask_emb, bert_targets, chunk_mask, bow


def main():
    p = argparse.ArgumentParser(description="Train DyadicConceptLM")
    p.add_argument("--data", type=str, default="input.txt")
    p.add_argument("--cache_dir", type=str, default=".")
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--retrain_bpe", action="store_true")
    p.add_argument("--steps", type=int, default=15000, help="Max steps (0 = train indefinitely until EMA patience stops)")
    p.add_argument("--bsz", type=int, default=2)
    p.add_argument("--chain", type=int, default=4)
    p.add_argument("--block", type=int, default=1024)
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--n_head", type=int, default=8)
    p.add_argument("--hidden_dim", type=int, default=1408)
    p.add_argument("--n_passes", type=int, default=6)
    p.add_argument("--n_chunks", type=int, default=16)
    p.add_argument("--share_backbone", action="store_true")
    p.add_argument("--l1_layer", type=int, default=1)
    p.add_argument("--l2_layer", type=int, default=3)
    p.add_argument("--no_deep_concept", action="store_true")
    p.add_argument("--scene_weight", type=float, default=0.05)
    p.add_argument("--fixed_chunk_len", type=int, default=64)
    p.add_argument("--slot_fatigue", action="store_true")
    p.add_argument("--shelf_multi_content", action="store_true")
    p.add_argument("--pre_final_concept", action="store_true")
    p.add_argument("--use_mtp", action="store_true")
    p.add_argument("--mtp_weight", type=float, default=0.10)
    p.add_argument("--use_ckpt", action="store_true")
    p.add_argument("--n_bw", type=int, default=1, help="BERT+BoW+JEPA windows per step")
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--ema_alpha", type=float, default=0.35)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--min_lr", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--save_ckpt", type=str, default="ckpt_dyadic_concept.pt")
    p.add_argument("--out", type=str, default="train_results.json")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = (device == "cuda") and torch.cuda.is_bf16_supported()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    bpe, tokens = load_or_build_dataset(args.data, args.vocab, cache_dir=args.cache_dir, retrain=args.retrain_bpe)
    data = torch.tensor(tokens, dtype=torch.int64)
    split = int(len(data) * 0.90)
    train_t, val_t = data[:split], data[split:]

    cfg = DyadicConceptConfig(
        vocab_size=bpe.vocab_size,
        block_size=args.block,
        d_model=args.d_model,
        n_head=args.n_head,
        hidden_dim=args.hidden_dim,
        n_passes=args.n_passes,
        n_chunks=args.n_chunks,
        share_backbone=args.share_backbone,
        l1_layer=args.l1_layer,
        l2_layer=args.l2_layer,
        deep_concept_readout=not args.no_deep_concept,
        fixed_concept_chunk_len=args.fixed_chunk_len,
        use_slot_fatigue=args.slot_fatigue,
        shelf_multi_content=args.shelf_multi_content,
        pre_final_concept=args.pre_final_concept,
        use_mtp=args.use_mtp,
        use_ckpt=args.use_ckpt,
    )
    model = DyadicConceptLM(cfg).to(device)

    resumed = False
    best_val = 1e9
    ck = None
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])
        resumed = True
        if ck.get("val_chain_ce") is not None:
            best_val = float(ck["val_chain_ce"])
        print(f"Resumed weights from {args.resume} (prev val_ce={best_val:.4f})", flush=True)

    opt = model.configure_optimizers(learning_rate=args.lr, router_lr=args.lr * 2.0)
    if ck is not None and "optimizer_state" in ck:
        opt.load_state_dict(ck["optimizer_state"])
        print("Restored AdamW optimizer_state", flush=True)

    toks_per_step = args.bsz * args.chain * args.block
    n_params = sum(p.numel() for p in model.parameters())
    print(f"DyadicConceptLM params={n_params:,} | toks/step={toks_per_step:,} | steps={args.steps} | lr={args.lr}->{args.min_lr}", flush=True)

    rng = torch.Generator(device="cpu").manual_seed(args.seed + (10000 if resumed else 0))
    mask_rng = torch.Generator(device="cpu").manual_seed(args.seed + 999 + (10000 if resumed else 0))
    warmup = min(100 if resumed else 200, max(1, (args.steps // 10) if args.steps > 0 else 100))
    cur_lr = args.lr

    t0 = time.time()
    no_improve = 0
    ema_val = best_val if resumed and best_val < 1e8 else None
    best_ema_val = ema_val
    history = []
    model.train()

    step = 0
    while args.steps == 0 or step < args.steps:
        step += 1
        if step <= warmup:
            lr = cur_lr * step / warmup
        elif args.steps > 0:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        else:
            lr = cur_lr
        for gi, pg in enumerate(opt.param_groups):
            pg["lr"] = lr * 2.0 if gi == 2 else lr

        opt.zero_grad(set_to_none=True)

        if resumed:
            w_aux1, l2_prog, w_l2, eps = 1.0, 1.0, 0.5, 0.02
            model.l2_scale = 1.0
        else:
            total_ref = args.steps if args.steps > 0 else 15000
            l2_start = int(total_ref * 0.15)
            w_aux1 = min(1.0, step / warmup)
            l2_prog = 0.0 if step <= l2_start else min(1.0, (step - l2_start) / warmup)
            model.l2_scale = l2_prog
            w_l2 = 0.5 * l2_prog
            eps = 0.2 + (0.02 - 0.2) * min(1.0, step / max(1, int(total_ref * 0.60)))
        model.branch1.eps_scale = eps
        model.branch2.eps_scale = eps

        xb, yb = get_contiguous_chain_batch(train_t, args.block, args.bsz, args.chain, device, rng)
        bert_wis = set(torch.randperm(args.chain, generator=mask_rng)[:args.n_bw].tolist()) if args.n_bw > 0 else set()
        n_bw = len(bert_wis)
        prev_l2 = None
        ntp_sum = 0.0

        for wi in range(args.chain):
            mflags = (torch.rand(xb[wi].shape, generator=mask_rng) < 0.075).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                ce, reg, st = model.window(
                    xb[wi], 0.001, causal=True, mask_emb_flags=mflags, prev_l2=prev_l2, targets=yb[wi]
                )
                prev_l2 = st["next_l2"]
                cj = 0.0
                if st["chunk_cw2"] is not None and st["chunk_clean"] is not None:
                    pn = model.branch2.jepa_next_proj(st["chunk_cw2"][:, :-1])
                    cj = (1.0 - F.cosine_similarity(pn, st["chunk_clean"][:, 1:], dim=-1)).mean()
                w_loss = (
                    ce + 0.001 * reg + w_l2 * cj + (args.scene_weight * l2_prog) * st["scene_loss"]
                    + args.mtp_weight * st["mtp_loss"]
                    + 0.005 * st["sw1"] + 0.001 * st["sw2"]
                    + 1e-3 * (st["z1"] + st["z2"])
                ) / args.chain
            w_loss.backward()
            ntp_sum += ce.item() / args.chain

            if wi in bert_wis:
                clean_c = st["chunk_clean"]
                bx, mf, by, cm, bow_t = make_bert_batch(xb[wi], args.n_chunks, bpe.vocab_size, 0.15, 0.15, mask_rng)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    b_mlm, _, bst = model.window(
                        bx, 0.0, causal=False, mask_emb_flags=mf,
                        targets=torch.where(by == -100, bx, by)
                    )
                    a1 = F.cross_entropy(bst["aux1_logits"].reshape(-1, bst["aux1_logits"].size(-1)), by.reshape(-1), ignore_index=-100)
                    ccw2 = bst["chunk_cw2"]
                    blp = F.log_softmax(model.branch2.aux_bow_head(ccw2), dim=-1)
                    a2_bow = (bow_t * ((bow_t + 1e-9).log() - blp)).sum(dim=-1)[cm].mean()
                    jp = model.branch2.jepa_proj(ccw2)
                    a2_jepa = (1.0 - F.cosine_similarity(jp, clean_c, dim=-1))[cm].mean()
                    b_loss = (
                        0.5 * b_mlm + w_aux1 * a1 + w_l2 * (a2_bow + a2_jepa)
                        + 0.005 * bst["sw1"] + 0.001 * bst["sw2"]
                        + 1e-3 * (bst["z1"] + bst["z2"])
                    ) / n_bw
                b_loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 100 == 0 or (args.steps > 0 and step == args.steps):
            dt = time.time() - t0
            tok_s = (step * toks_per_step) / max(1e-6, dt)
            mem = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
            step_str = f"{step}/{args.steps}" if args.steps > 0 else f"{step}"
            print(f"[Step {step_str}] train_ce {ntp_sum:.4f} (ppl {math.exp(min(20, ntp_sum)):.1f}) | lr {lr:.2e} | {tok_s/1e3:.1f}k tok/s | mem {mem:.2f}GB", flush=True)

        if step % args.eval_every == 0 or (args.steps > 0 and step == args.steps):
            saved_l2 = model.l2_scale
            model.l2_scale = 1.0
            val_res = model.eval_chain(val_t, block=args.block, bsz=2, chain=args.chain, max_chains=64, device=device)
            val_ce = val_res["ce"]
            val_ppl = math.exp(min(20.0, val_ce))
            ema_val = val_ce if ema_val is None else (args.ema_alpha * val_ce + (1.0 - args.ema_alpha) * ema_val)
            if best_ema_val is None:
                best_ema_val = ema_val
            print(f"  >> EVAL step {step}: val_chain_ce={val_ce:.4f} (ppl {val_ppl:.2f}) | ema={ema_val:.4f} (best_ema={best_ema_val:.4f})", flush=True)

            history.append({"step": step, "val_chain_ce": round(val_ce, 4), "ema_val": round(ema_val, 4), "val_ppl": round(val_ppl, 2)})
            if val_ce < best_val:
                best_val = val_ce
                if args.save_ckpt and args.save_ckpt.lower() != "none":
                    torch.save({
                        "model_state": model.state_dict(),
                        "optimizer_state": opt.state_dict(),
                        "config": cfg.__dict__,
                        "val_chain_ce": val_ce,
                        "step": step,
                    }, args.save_ckpt)
                    print(f"  >> Saved best ckpt ({val_ce:.4f}) -> {args.save_ckpt}", flush=True)

            if ema_val <= best_ema_val:
                best_ema_val = ema_val
                no_improve = 0
            else:
                no_improve += 1
                print(f"  >> EMA worsened ({no_improve}/{args.patience if args.patience > 0 else 'inf'})", flush=True)
                if args.steps == 0 and no_improve % 2 == 0:
                    cur_lr = max(args.min_lr, cur_lr * 0.75)
                    print(f"  >> Decayed indefinite LR -> {cur_lr:.2e}", flush=True)
            model.l2_scale = saved_l2
            if args.patience > 0 and no_improve >= args.patience:
                print(f"Early stopping at step {step} (best_val={best_val:.4f}, best_ema={best_ema_val:.4f})", flush=True)
                break

    dt = time.time() - t0
    tok_s = (step * toks_per_step) / max(1e-6, dt)
    peak_gb = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({
            "steps": step, "params": n_params,
            "tok_per_s": round(tok_s, 1), "peak_vram_gb": round(peak_gb, 3),
            "train_s": round(dt, 1), "best_val_chain_ce": round(best_val, 4),
            "history": history,
        }, f, indent=2)
    print(f"DONE: best_val={best_val:.4f} (ppl {math.exp(min(20, best_val)):.2f}) | {tok_s/1e3:.1f}k tok/s | mem={peak_gb:.2f}GB", flush=True)


if __name__ == "__main__":
    main()
