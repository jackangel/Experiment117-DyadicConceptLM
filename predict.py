"""
predict.py - Generate text from a trained DyadicConceptLM checkpoint.

Usage:
  python predict.py --checkpoint ckpt_dyadic_concept.pt --tokenizer tokenizer_input_4096.json --prompt "Once upon a time"
  python predict.py --checkpoint ckpt_dyadic_concept.pt --tokenizer tokenizer_input_4096.json --interactive
"""
import argparse
import torch

from model import DyadicConceptConfig, DyadicConceptLM
from tokenizer import FastBPE


def generate_text(model: DyadicConceptLM, bpe: FastBPE, prompt: str,
                  max_tokens: int = 320, temperature: float = 0.65,
                  top_k: int = 40, repetition_penalty: float = 1.08,
                  use_immune_refractory: bool = False, stride_ratio: float = 0.5,
                  min_p: float = 0.0, contrastive_alpha: float = 0.0,
                  contrastive_short_window: int = 32, best_of_n: int = 1,
                  lookahead_chunk: int = 32, device: str = "cuda") -> str:
    ids = bpe.encode(prompt)
    if len(ids) == 0:
        ids = [0]
    p_tensor = torch.tensor(ids, dtype=torch.int64, device=device).unsqueeze(0)
    out = model.generate(
        p_tensor, max_new_tokens=max_tokens, temperature=temperature,
        top_k=top_k, repetition_penalty=repetition_penalty,
        use_immune_refractory=use_immune_refractory, stride_ratio=stride_ratio,
        min_p=min_p, contrastive_alpha=contrastive_alpha,
        contrastive_short_window=contrastive_short_window,
        best_of_n=best_of_n, lookahead_chunk=lookahead_chunk,
    )
    return bpe.decode(out[0, len(ids):].tolist())


def main():
    p = argparse.ArgumentParser(description="Generate text with DyadicConceptLM")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--tokenizer", type=str, default="tokenizer_input_4096.json")
    p.add_argument("--prompt", type=str, default="It was a dark and stormy night, and ")
    p.add_argument("--max_tokens", type=int, default=320)
    p.add_argument("--temperature", type=float, default=0.65)
    p.add_argument("--top_k", type=int, default=40)
    p.add_argument("--repetition_penalty", type=float, default=1.08)
    p.add_argument("--use_immune_refractory", action="store_true")
    p.add_argument("--stride_ratio", type=float, default=0.5)
    p.add_argument("--min_p", type=float, default=0.0)
    p.add_argument("--contrastive_alpha", type=float, default=0.0)
    p.add_argument("--contrastive_short_window", type=int, default=32)
    p.add_argument("--best_of_n", type=int, default=1)
    p.add_argument("--lookahead_chunk", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--interactive", action="store_true")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    bpe = FastBPE.load(args.tokenizer)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = DyadicConceptConfig.from_dict(ck["config"])
    model = DyadicConceptLM(cfg).to(device).eval()
    model.load_state_dict(ck["model_state"])
    print(f"Loaded {args.checkpoint} (val_chain_ce={ck.get('val_chain_ce', '?')}, params={sum(p.numel() for p in model.parameters()):,})", flush=True)

    if args.interactive:
        print("Interactive mode (type 'quit' to exit):", flush=True)
        while True:
            try:
                prompt = input("\nPrompt> ")
            except EOFError:
                break
            if prompt.strip().lower() in ("quit", "exit"):
                break
            print(prompt + generate_text(
                model, bpe, prompt, args.max_tokens, args.temperature,
                args.top_k, args.repetition_penalty,
                args.use_immune_refractory, args.stride_ratio,
                args.min_p, args.contrastive_alpha, args.contrastive_short_window,
                args.best_of_n, args.lookahead_chunk, device
            ), flush=True)
    else:
        cont = generate_text(
            model, bpe, args.prompt, args.max_tokens, args.temperature,
            args.top_k, args.repetition_penalty,
            args.use_immune_refractory, args.stride_ratio,
            args.min_p, args.contrastive_alpha, args.contrastive_short_window,
            args.best_of_n, args.lookahead_chunk, device
        )
        print(f"\n=== PROMPT ===\n{args.prompt}\n\n=== GENERATED ===\n{cont}", flush=True)


if __name__ == "__main__":
    main()
