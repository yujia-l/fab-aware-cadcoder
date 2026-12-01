"""Shared helpers. Prompt building and code extraction are copied from the
official CAD-Coder batch_inference.py so that B0 matches the released setup."""
import json
import random
import re


def build_prompt(user_content):
    return (f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n")


def extract_code(response):
    m = re.search(r'\\boxed\{```python\n(.*?)```\}', response, re.DOTALL)
    if m:
        return m.group(1).strip()
    m = re.search(r'```python\n(.*?)```', response, re.DOTALL)
    if m:
        return m.group(1).strip()
    return response


def load_data(path):
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def select_indices(n_total, n, seed):
    """Fixed random subset (sorted) so every model is evaluated on the same prompts.
    Subsets are nested: the first 20 of a seed's permutation are inside its first 1000,
    so a smoke test's outputs are reused by the full run."""
    idxs = list(range(n_total))
    if n is not None and n < n_total:
        random.Random(seed).shuffle(idxs)
        idxs = sorted(idxs[:n])
    return idxs


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
