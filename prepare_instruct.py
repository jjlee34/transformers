import os
import statistics

import numpy as np

from prepare_data import DATA_DIR, EOT, download
from tokenizer import BPETokenizer

# prepares TinyStories-Instruct for fine-tuning. every example is an instruction
# (some of: words to use, story features, a sentence to include, a summary) followed
# by a story that follows it. the pre-trained model only continues text; fine-tuning
# on these teaches it to write the story an instruction asks for
#
# each example is stored as prompt tokens + story tokens + <|endoftext|>, along with
# the prompt length, so finetune.py can train on the story tokens only (loss masking)

BASE_URL = "https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct/resolve/main/"
TRAIN_FILE = "TinyStories-Instruct-train.txt"
VAL_FILE = "TinyStories-Instruct-valid.txt"
# the full train file is 2.7GB; the first 150MB has far more examples than we train on
TRAIN_BYTES = 150_000_000

# the model's context is 256 tokens; an example also needs one more token as the
# last target, so prompt + story + <|endoftext|> can be at most 257 tokens
BLOCK_SIZE = 256

# the fields come in random order in the file (sometimes the summary is after the
# story); they are rebuilt in this order with the story always last
FIELDS = ["Words", "Features", "Random sentence", "Summary", "Story"]

def parse_example(text):
    # a line starting with a field name starts that field; any other line continues
    # the current field (stories run over many lines)
    fields, current = {}, None
    for line in text.strip().split("\n"):
        for name in FIELDS:
            if line.startswith(name + ":"):
                current = name
                fields[name] = line[len(name) + 1:]
                break
        else:
            if current is None:
                return None
            fields[current] += "\n" + line
    fields = {name: value.strip() for name, value in fields.items()}
    if not fields.get("Story"):
        return None
    return fields

def make_prompt(fields):
    # the same format is built by inference.py, so the model sees what it was tuned on
    lines = [f"{name}: {fields[name]}" for name in FIELDS[:-1] if fields.get(name)]
    return "\n".join(lines) + "\nStory:\n"

def read_examples(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        text = f.read()
    parts = text.split(EOT)
    # a partial download can cut the last example off, so drop it
    if not text.rstrip().endswith(EOT):
        parts = parts[:-1]
    examples = [parse_example(p) for p in parts if p.strip()]
    return [e for e in examples if e is not None]

def encode_examples(tok, examples, out_path):
    eot_id = tok.special_tokens[EOT]
    tokens, offsets, prompt_lens = [], [0], []
    n_long = 0
    for fields in examples:
        # prompt and story are encoded separately so the boundary between them is exact
        prompt_ids = tok.encode(make_prompt(fields))
        story_ids = tok.encode(fields["Story"]) + [eot_id]
        ids = prompt_ids + story_ids
        # skip examples that don't fit, rather than cut them: a cut story has no
        # <|endoftext|>, so the model would never learn to end it
        if len(ids) > BLOCK_SIZE + 1:
            n_long += 1
            continue
        tokens.extend(ids)
        offsets.append(len(tokens))
        prompt_lens.append(len(prompt_ids))
    np.savez(out_path,
             tokens=np.array(tokens, dtype=np.uint16),
             offsets=np.array(offsets, dtype=np.int64),
             prompt_lens=np.array(prompt_lens, dtype=np.int32))
    lengths = np.diff(offsets)
    print(f"  kept {len(prompt_lens):,} of {len(examples):,} examples "
          f"({n_long:,} longer than {BLOCK_SIZE + 1} tokens skipped)")
    print(f"  median prompt {statistics.median(prompt_lens):.0f} tokens, "
          f"median example {statistics.median(lengths):.0f} tokens, "
          f"{len(tokens):,} tokens total")

if __name__ == "__main__":
    tok_path = os.path.join(DATA_DIR, "tokenizer.json")
    if not os.path.exists(tok_path):
        raise SystemExit("No tokenizer found. Run `python prepare_data.py` first.")
    # the pre-training tokenizer: the fine-tuned model must use the same token ids
    tok = BPETokenizer()
    tok.load(tok_path)

    os.makedirs(DATA_DIR, exist_ok=True)
    train_path = download(TRAIN_FILE, TRAIN_BYTES, base_url=BASE_URL)
    val_path = download(VAL_FILE, base_url=BASE_URL)

    for split, path in (("val", val_path), ("train", train_path)):
        examples = read_examples(path)
        print(f"\n{split}: {len(examples):,} examples. first prompt:")
        print(make_prompt(examples[0]))
        encode_examples(tok, examples, os.path.join(DATA_DIR, f"instruct_{split}.npz"))
