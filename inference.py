import argparse
import glob
import os

import torch

from model import GPT
from prepare_instruct import make_prompt
from tokenizer import BPETokenizer

# generates text from a trained checkpoint without retraining
# usage:
#   python inference.py
#   python inference.py --prompt "Lily had a red ball" --num_samples 3 --temperature 0.7
#   python inference.py --ckpt checkpoints/rmsnorm.pt
# instruction prompts, for a fine-tuned model (finetune.py):
#   python inference.py --ckpt checkpoints/instruct.pt --words "moon, spoon, brave" \
#       --features "Dialogue, BadEnding" --summary "A girl loses her spoon on a trip to the moon."

def latest_checkpoint():
    # newest file in checkpoints/, falling back to the older single-file location
    ckpts = glob.glob(os.path.join("checkpoints", "*.pt"))
    return max(ckpts, key=os.path.getmtime) if ckpts else "mini_gpt.pt"

def load_model(path, device, attn="sdpa"):
    # attn picks how attention is computed, not what: the fused version gives the same
    # output (to ~1e-5) and generates about 2x faster on MPS, so it is the default here
    ckpt = torch.load(path, map_location=device)
    if "config" in ckpt:
        config, state = ckpt["config"], ckpt["model"]
        arch = ", ".join(f"{k}={config[k]}" for k in ("norm", "pos", "mlp", "n_kv_heads")
                         if config.get(k) is not None)
        print(f"Loaded {path} (step {ckpt['step']}, val loss {ckpt['val_loss']:.3f}"
              f"{', ' + arch if arch else ''})")
    else:
        # older checkpoints hold only the weights; recover the sizes from their shapes.
        # n_heads can't be read from the weights, so it falls back to train.py's value
        state = ckpt
        config = dict(
            vocab_size=state["token_emb.weight"].shape[0],
            d_model=state["token_emb.weight"].shape[1],
            n_heads=8,
            n_layers=len({k.split(".")[1] for k in state if k.startswith("blocks.")}),
            max_seq_len=state["pos_emb.weight"].shape[0],
        )
        print(f"Loaded {path} (weights only; assuming n_heads=8)")
    # dropout only matters in training
    config = {**config, "dropout": 0.0, "attn": attn}
    model = GPT(**config).to(device)
    model.load_state_dict(state)
    model.eval()
    return model

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=None, help="set for repeatable output")
    parser.add_argument("--ckpt", default=None, help="default: newest file in checkpoints/")
    parser.add_argument("--tokenizer", default=os.path.join("data", "tokenizer.json"))
    parser.add_argument("--attn", default="sdpa", choices=["sdpa", "manual"],
                        help="fused or step-by-step attention (same output)")
    # any of these builds an instruction prompt in the fine-tuning format instead of --prompt
    parser.add_argument("--words", help='words the story should use, e.g. "dog, ball, happy"')
    parser.add_argument("--features", help="Dialogue, BadEnding, Conflict, Foreshadowing, "
                                           "MoralValue, Twist (comma-separated)")
    parser.add_argument("--sentence", help="a sentence the story should include")
    parser.add_argument("--summary", help="what the story should be about")
    args = parser.parse_args()

    instruction = {"Words": args.words, "Features": args.features,
                   "Random sentence": args.sentence, "Summary": args.summary}
    prompt = make_prompt(instruction) if any(instruction.values()) else args.prompt

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if args.seed is not None:
        torch.manual_seed(args.seed)

    tok = BPETokenizer()
    tok.load(args.tokenizer)
    eot_id = tok.special_tokens["<|endoftext|>"]

    model = load_model(args.ckpt or latest_checkpoint(), device, attn=args.attn)
    if model.token_emb.weight.shape[0] != tok.vocab_size:
        raise SystemExit(f"Checkpoint vocab ({model.token_emb.weight.shape[0]}) doesn't match "
                         f"tokenizer vocab ({tok.vocab_size}); wrong tokenizer for this model?")

    prompt_ids = tok.encode(prompt)
    for i in range(args.num_samples):
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = model.generate(idx, max_new_tokens=args.max_new_tokens,
                             temperature=args.temperature, top_k=args.top_k, eot_id=eot_id)
        print(f"\n--- sample {i + 1} ---")
        print(tok.decode([t for t in out[0].tolist() if t != eot_id]))
