import argparse
import csv
import math
import os
import time

import numpy as np
import torch

from inference import load_model
from prepare_instruct import BLOCK_SIZE
from tokenizer import BPETokenizer

# supervised fine-tuning (SFT): starts from a pre-trained checkpoint and trains on
# instruction -> story examples from prepare_instruct.py, so the model learns to write
# the story an instruction asks for instead of only continuing text
#   python finetune.py --name instruct
#   python finetune.py --name instruct_nomask --train_on_prompt   # A/B: no loss masking
parser = argparse.ArgumentParser()
parser.add_argument("--name", default="instruct", help="run name, used for the log and checkpoint files")
parser.add_argument("--base", default=os.path.join("checkpoints", "modern_epoch.pt"),
                    help="pre-trained checkpoint to start from")
parser.add_argument("--steps", type=int, default=2000)
# by default the loss covers only the story tokens. with this flag it also covers the
# prompt, i.e. the model is also trained to write instructions
parser.add_argument("--train_on_prompt", action="store_true")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

torch.manual_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

DATA_DIR = "data"
if not os.path.exists(os.path.join(DATA_DIR, "instruct_train.npz")):
    raise SystemExit("No instruct data found. Run `python prepare_instruct.py` first.")

tok = BPETokenizer()
tok.load(os.path.join(DATA_DIR, "tokenizer.json"))
eot_id = tok.special_tokens["<|endoftext|>"]

data = {split: dict(np.load(os.path.join(DATA_DIR, f"instruct_{split}.npz")))
        for split in ("train", "val")}
for split, d in data.items():
    print(f"{split}: {len(d['prompt_lens']):,} examples, {len(d['tokens']):,} tokens")

# the pre-trained model: same architecture and weights, training continues from here
model = load_model(args.base, device)
model.train()
# saved with the fine-tuned weights so inference.py can rebuild the model
MODEL_CONFIG = torch.load(args.base, map_location="cpu")["config"]

BATCH_SIZE = 32
EVAL_INTERVAL = 100
MAX_STEPS = args.steps

# lower than pre-training (1e-3 -> 1e-4): the model already knows the language, and
# large updates would overwrite that instead of adjusting it
MAX_LR = 3e-4
MIN_LR = 3e-5
WARMUP_STEPS = 50

def get_lr(step):
    if step < WARMUP_STEPS:
        return MAX_LR * (step + 1) / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / max(1, MAX_STEPS - WARMUP_STEPS)
    return MIN_LR + 0.5 * (MAX_LR - MIN_LR) * (1 + math.cos(math.pi * progress))

batch_gen = torch.Generator().manual_seed(args.seed)

def get_batch(split, generator=batch_gen, mask_prompt=True):
    # one example per row. examples have different lengths, so each row is padded to
    # BLOCK_SIZE; padded positions get target -100, which cross_entropy ignores.
    # padding is at the end and attention is causal, so it never affects real tokens.
    # every batch has the same shape, which MPS runs faster than changing shapes
    d = data[split]
    ix = torch.randint(len(d["prompt_lens"]), (BATCH_SIZE,), generator=generator).tolist()
    x = torch.full((BATCH_SIZE, BLOCK_SIZE), eot_id, dtype=torch.long)
    y = torch.full((BATCH_SIZE, BLOCK_SIZE), -100, dtype=torch.long)
    for row, i in enumerate(ix):
        seq = torch.from_numpy(d["tokens"][d["offsets"][i]:d["offsets"][i + 1]].astype(np.int64))
        n = len(seq) - 1
        x[row, :n] = seq[:-1]
        y[row, :n] = seq[1:]
        if mask_prompt:
            # loss masking: y[t] is the token after x[t], so the targets y[0 .. p-2]
            # are prompt tokens 1 .. p-1. ignoring them leaves y[p-1] (the first
            # story token) onward, so the model is graded only on the story
            y[row, :d["prompt_lens"][i] - 1] = -100
    return x.to(device), y.to(device)

decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
optimizer = torch.optim.AdamW([
    {"params": decay, "weight_decay": 0.1},
    {"params": no_decay, "weight_decay": 0.0},
], lr=MAX_LR, betas=(0.9, 0.95))
GRAD_CLIP = 1.0

os.makedirs("checkpoints", exist_ok=True)
CKPT_PATH = os.path.join("checkpoints", f"{args.name}.pt")
os.makedirs("logs", exist_ok=True)
LOG_PATH = os.path.join("logs", time.strftime(f"{args.name}_%Y%m%d_%H%M%S.csv"))
log_file = open(LOG_PATH, "w", newline="")
log = csv.writer(log_file)
log.writerow(["step", "tokens", "train_loss", "val_loss", "lr", "elapsed_s"])

@torch.no_grad()
def estimate_loss(eval_iters=20):
    # always story tokens only, even with --train_on_prompt, so runs stay comparable
    model.eval()
    out = {}
    for split in ("train", "val"):
        eval_gen = torch.Generator().manual_seed(1234)
        losses = torch.zeros(eval_iters)
        for i in range(eval_iters):
            x, y = get_batch(split, generator=eval_gen)
            _, loss = model(x, y)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

print(f"\nFine-tuning '{args.name}' from {args.base} for {MAX_STEPS} steps "
      f"({MAX_STEPS * BATCH_SIZE / len(data['train']['prompt_lens']):.2f} epochs) on {device}, "
      f"loss on {'prompt + story' if args.train_on_prompt else 'story only'}")
print(f"Logging to {LOG_PATH}")
t0 = time.time()
best_val, best_step = float("inf"), None
n_tokens = 0
for step in range(MAX_STEPS):
    lr = get_lr(step)
    for group in optimizer.param_groups:
        group["lr"] = lr

    xb, yb = get_batch("train", mask_prompt=not args.train_on_prompt)
    _, loss = model(xb, yb)
    n_tokens += int((xb != eot_id).sum())

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    optimizer.step()

    if step % EVAL_INTERVAL == 0 or step == MAX_STEPS - 1:
        # step 0's eval is taken after one update, close to the pre-trained model
        losses = estimate_loss()
        elapsed = time.time() - t0
        marker = ""
        if losses["val"] < best_val:
            best_val, best_step = losses["val"], step
            torch.save({
                "model": model.state_dict(),
                "config": MODEL_CONFIG,
                "step": step,
                "val_loss": best_val,
                "base": args.base,
            }, CKPT_PATH)
            marker = " *"
        print(f"  step {step:5d} | train loss {losses['train']:.3f} | "
              f"val loss {losses['val']:.3f} | lr {lr:.2e} | {elapsed:.1f}s elapsed{marker}")
        log.writerow([step, n_tokens, f"{losses['train']:.4f}", f"{losses['val']:.4f}",
                      f"{lr:.3e}", f"{elapsed:.1f}"])
        log_file.flush()

log_file.close()
print(f"\nFine-tuning done in {time.time() - t0:.1f}s")
print(f"Best val loss {best_val:.3f} at step {best_step}, saved to {CKPT_PATH}")
