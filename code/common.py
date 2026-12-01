"""Shared helpers. Prompt building and code extraction are copied from the
official CAD-Coder batch_inference.py so that B0 matches the released setup."""
import json
import random
import re


# Header of every test prompt (cad_data_test_cot.json): the CoT instruction the released model was
# GRPO-trained and is evaluated with. train_high/middle prompts instead use SHORT_HEADER (code only).
COT_HEADER = "Please create a CadQuery Python code to generate a model based on the following description. The reasoning process MUST BE enclosed within <think> </think> tags. The final CadQuery code MUST BE put in \\boxed{```python\ncode\n```} with ONLY the executable code inside the box, nothing else.The final model is represented by r.\n\nIn the <think> section, simulate the thought process of an engineer converting text descriptions into a CAD model. Follow these steps:\n\n1. **Description Analysis**:\n   - Break down the description into different parts or components\n   - Identify key parameters for each part (coordinate systems, Euler angles, translation vectors)\n   - Understand the spatial relationships and assembly sequence between parts\n\n2. **Coordinate System Planning**:\n   - Determine the coordinate systems used for each part\n   - Parse how Euler angle rotations and translation vectors are applied\n   - Ensure understanding of local-to-global coordinate system transformations\n\n3. **Sketch Construction Strategy**:\n   - Analyze how to create each 2D sketch (loops, lines, points)\n   - Determine scaling factors for each sketch\n   - Plan how to transform sketches into 3D space\n\n4. **Extrusion Operation Planning**:\n   - Identify extrusion parameters for each part (direction, distance)\n   - Understand how to add extrusions to existing solids (new or merge)\n   - Verify dimensions after extrusion match the description\n\n5. **Code Implementation Strategy**:\n   - Plan the sequence of CadQuery operations\n   - Determine necessary CadQuery functions and methods\n   - Consider how to organize code for clarity and readability\n\n6. **When scaling in CadQuery:**:\n   - Directly scale the size, define a scaling factor variable, and apply the scaling factor directly to all coordinates and dimensions\n   - Don't try to use a non-existent `.scale()` method on Workplane objects\n\nAfter your thinking process, provide clean, working CadQuery Python code to create the 3D model.\nThink step by step, but only keep a minimum draft for each thinking step, with 50 words at most.\ndescription:\n"
SHORT_HEADER = "Please based on the following description, create a CAD-Query Code to generate a model:\n"


def to_cot_prompt(user_content):
    """Rewrite a train-file prompt into the test-time CoT prompt (same description, test header)."""
    if user_content.startswith(COT_HEADER):
        return user_content
    if user_content.startswith(SHORT_HEADER):
        return COT_HEADER + user_content[len(SHORT_HEADER):]
    raise ValueError("unknown prompt header: " + user_content[:80])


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
