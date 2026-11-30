import argparse
import os
import random
import re

import torch

from inference import load_model
from prepare_instruct import BLOCK_SIZE, VAL_FILE, make_prompt, read_examples
from prepare_data import DATA_DIR
from tokenizer import BPETokenizer

# measures instruction following, which loss alone doesn't show. each model writes a
# story for the same validation prompts, and the stories are checked for:
#   words    - share of requested words that appear in the story
#   dialogue - share of "Dialogue" prompts whose story has quoted speech
#   finished - share of stories that end with <|endoftext|> within the context
# usage:
#   python eval_instruct.py                                   # base vs fine-tuned
#   python eval_instruct.py --ckpts checkpoints/instruct.pt checkpoints/instruct_nomask.pt

def uses_word(word, story):
    # match the start of a word, so "jump" also counts "jumped" and "jumping".
    # irregular forms ("run" -> "ran") are missed, so scores are slightly low
    return re.search(r"\b" + re.escape(word.lower()), story.lower()) is not None

def score(examples, stories, finished):
    word_hits = word_total = dialogue_hits = dialogue_total = 0
    for fields, story in zip(examples, stories):
        words = [w.strip() for w in fields["Words"].split(",") if w.strip()]
        word_hits += sum(uses_word(w, story) for w in words)
        word_total += len(words)
        if "Dialogue" in fields.get("Features", ""):
            dialogue_total += 1
            dialogue_hits += '"' in story
    return {
        "words": word_hits / word_total,
        "dialogue": dialogue_hits / max(1, dialogue_total),
        "finished": sum(finished) / len(finished) if finished else float("nan"),
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpts", nargs="+", default=[os.path.join("checkpoints", "modern_epoch.pt"),
                                                       os.path.join("checkpoints", "instruct.pt")])
    parser.add_argument("--n", type=int, default=100, help="number of prompts")
    parser.add_argument("--show", type=int, default=2, help="stories to print per model")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tok = BPETokenizer()
    tok.load(os.path.join(DATA_DIR, "tokenizer.json"))
    eot_id = tok.special_tokens["<|endoftext|>"]

    # validation prompts that ask for specific words; the same ones for every model
    examples = [e for e in read_examples(os.path.join(DATA_DIR, VAL_FILE)) if e.get("Words")]
    random.Random(args.seed).shuffle(examples)
    examples = examples[:args.n]

    # the human-written reference stories, as an upper bound for the word check
    ref = score(examples, [e["Story"] for e in examples], [])
    print(f"reference stories: words {ref['words']:.0%}, dialogue {ref['dialogue']:.0%}\n")

    results = {}
    for path in args.ckpts:
        model = load_model(path, device)
        torch.manual_seed(args.seed)
        stories, finished = [], []
        for fields in examples:
            prompt_ids = tok.encode(make_prompt(fields))
            idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            # stay within the context, where the KV cache applies and the model was trained
            out = model.generate(idx, max_new_tokens=BLOCK_SIZE - len(prompt_ids),
                                 temperature=0.8, top_k=40, eot_id=eot_id)
            new = out[0, len(prompt_ids):].tolist()
            finished.append(eot_id in new)
            stories.append(tok.decode([t for t in new if t != eot_id]).strip())
        results[path] = score(examples, stories, finished)
        for fields, story in list(zip(examples, stories))[:args.show]:
            print(f"\n{make_prompt(fields)}{story}\n")
        print("-" * 60)

    print(f"\n{'checkpoint':40s} {'words':>7s} {'dialogue':>9s} {'finished':>9s}")
    for path, r in results.items():
        print(f"{path:40s} {r['words']:7.0%} {r['dialogue']:9.0%} {r['finished']:9.0%}")
    print(f"{'reference stories':40s} {ref['words']:7.0%} {ref['dialogue']:9.0%}")
