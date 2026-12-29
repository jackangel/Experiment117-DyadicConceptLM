# DyadicConceptLM

**DyadicConceptLM** (`DyadicConceptConfig`, `DyadicConceptBlock`, `DyadicShelfAttention`, `CoherenceWriteGate`, `ConceptBranchL1`, `ConceptLevel2`) is a consumer-GPU-friendly hierarchical language model engineered for strong generalization, long-range narrative coherence, and multi-scale sequence geometry.

On a single **RTX 3060 Laptop GPU (6 GB VRAM)** trained exclusively on a 23.36M-token fiction corpus (`input.txt`, BPE-4096), `DyadicConceptLM` reduces held-out 4,096-token chain validation cross-entropy from **`4.0813` nats (`ppl 59.22`)** down to **`2.7866` nats (`ppl 16.23`)** (`-1.2947` nats) using only **`3.16–3.35 GB` peak VRAM**.

---

## Architecture Overview

`DyadicConceptLM` unifies three complementary mechanisms inside a 6-layer (`d_model=512`, `n_head=8`, `hidden_dim=1408`, ~`37M` params) backbone:

### 1. Multi-Scale Dyadic Shelf Attention (`DyadicShelfAttention`)
Each `DyadicConceptBlock` replaces standard quadratic self-attention with a hybrid local-plus-global attention engine:
- **Local Dyadic Octaves + Causal Conv:** A causal depthwise `Conv1d` (`k=4`) combined with exponentially spaced causal shifts ($\Delta_k = 2^k$, capped at `max_local_stride=128`) and a dense causal **RoPE sliding window** (`local_window=256`).
- **Two-Stage Coarse-to-Fine Shelf Retrieval:** Context is partitioned into `chunk_size=64` shelves. Each shelf is summarized via salience-weighted + max pooling into `map_dim=32` landmarks; sub-blocks causally retrieve `top_k=4` past shelves (anchor + content-matched) and perform exact RoPE dot-product attention over the gathered uncompressed keys/values, fused with the local branch via a learned per-head sigmoid gate.

### 2. State-Conditioned Coherence Write-Gating (`CoherenceWriteGate`)
Every layer update and concept readout passes through a low-rank (`rank=16`), state-conditioned write gate:
$$f = \sigma\big(W_{\text{dn}}(W_{\text{up},\Delta}\Delta + W_{\text{up},x}\text{RMSNorm}(x)) + b_{\text{init}}\big), \quad x \leftarrow x + \gamma (f \odot \Delta) + \beta$$
Initialized near-open (`b_init = +4.0`) with an $L_1$ write-laziness penalty (`0.001`), the gate selectively filters noisy updates from overwriting the residual stream and acts as a strong regularizer against memorization.

### 3. Two-Level Hierarchical Concept Memory (`ConceptBranchL1` + `ConceptLevel2`)
- **Level 1 (`ConceptBranchL1`, Layer 1):** Routes tokens into `128` learned concept slots per `64`-token chunk, maintaining both a **global cumulative state** and an **exponentially recency-decayed state** (`chunk_decay=0.80`) with learnable per-concept mixing (`recency_logit`) and causal slot-to-slot self-attention.
- **Level 2 (`ConceptLevel2`, Layer 3):** Clusters L1 concept slots into `64` higher-level abstract concepts with **cross-window state carry** (`prev_l2`) across `1,024`-token boundaries, multi-head context query readout, and optional **refractory slot-depletion** (`--slot_fatigue`) to prevent entity repetition loops.
- **Deep Concept Readout:** A final cross-attention readout (`final_c_q` / `final_c_k`) directly queries L2 abstract slots before the LM head.
- **Semantic Self-Supervision (Training Only):** Alongside causal next-token prediction, `25%` of windows receive masked-chunk BERT reconstruction (`0.5`), L1 token supervision (`aux1`), and L2 Bag-of-Words + JEPA + causal next-chunk JEPA (`cjepa`) + scene continuity losses.

---

## Verified Experimental Record (`input.txt`, BPE-4096, RTX 3060 6 GB)

| Configuration | Params | Val Chain CE | Val PPL | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (`ConceptKernelE3`, shared 4-pass, `block=512`) | 7.28M | `4.0813` | `59.22` | `0.74 GB` |
| Cycle 1 (`2.46M` tok): Flash RoPE Rival vs `DyadicShelf` | 7.28M / 7.78M | `5.3782` vs `4.7450` | `216.6` vs `115.0` | `1.14 GB` |
| Cycle 6 (`6` unshared layers, `384d`, `n_chunks=16`) | 21.36M | `3.0518` | `21.15` | `2.18 GB` |
| Cycle 8 (`6` unshared layers, `512d`, `L1@1`, `L2@3`, `deep_concept`) | 36.88M | **`2.7866`** | **`16.23`** | `3.16 GB` |
| Cycle 9 (`+ fixed_chunk_len=64, slot_fatigue, shelf_multi_content, MTP`) | 37.41M | `2.7907` | `16.29` | `3.35 GB` |

*Diagnostic check at `2.7879` (`ppl 16.25`): Clean Train CE = `2.8719`, Val Tail CE = `2.7205` (`-0.1514` nats generalization gap — zero overfitting after 30+ epochs); L1+L2 ablation = `+0.1224` nats (`dCE_L2 = +0.1154`).*

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train on a Text File (`input.txt`)
Standard 15,000-step cosine run (`~3.2 GB` VRAM):
```bash
python train.py --data input.txt --steps 15000 --lr 8e-4 --min_lr 2e-5 --save_ckpt ckpt_dyadic_concept.pt
```
With Cycle 9 upgrades (fixed concept chunk length, refractory slot fatigue, multi-content shelf retrieval, and multi-token prediction):
```bash
python train.py --data input.txt --steps 15000 --fixed_chunk_len 64 --slot_fatigue --shelf_multi_content --pre_final_concept --use_mtp --save_ckpt ckpt_dyadic_concept.pt
```
Resume indefinitely until EMA-smoothed validation loss stops improving (`--steps 0 --patience 6`):
```bash
python train.py --data input.txt --steps 0 --resume ckpt_dyadic_concept.pt --patience 6 --ema_alpha 0.35 --lr 1e-4 --min_lr 1.5e-5 --save_ckpt ckpt_dyadic_concept.pt
```

### 3. Generate Text
Single prompt:
```bash
python predict.py --checkpoint ckpt_dyadic_concept.pt --tokenizer tokenizer_input_4096.json --prompt "It was a dark and stormy night, " --max_tokens 320 --temperature 0.65
```
Interactive mode:
```bash
python predict.py --checkpoint ckpt_dyadic_concept.pt --tokenizer tokenizer_input_4096.json --interactive
```
