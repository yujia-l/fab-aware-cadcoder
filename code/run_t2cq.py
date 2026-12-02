"""Generate CadQuery code with the Text-to-CadQuery models (ricemonster/Text-to-CadQuery-Qwen2.5-*) on our test
prompts. Same prompt subset and sampling as B0 (T = 0.7, top_p = 0.7, 4096 tokens, fp16); only the prompt wrapper
differs: their "### Instruction:" format with the plain description (no CAD-Coder CoT header).

  python run_t2cq.py --model ricemonster/Text-to-CadQuery-Qwen2.5-0.5B --data cad_data_test_cot.json --out x.jsonl --n 200

Output has the same fields as run_inference.py, so execute.py + evaluate.py --fab work unchanged.
"""
import argparse
import json
import os
import re
import time

from common import COT_HEADER, load_data, select_indices


def description(user_content):
    assert user_content.startswith(COT_HEADER), "unexpected prompt header"
    return user_content[len(COT_HEADER):].strip()


def t2cq_prompt(desc):
    return f"### Instruction:\n{desc}\n\n### Response:\n"


def adapt_code(text):
    """Their scripts end with `result = ...` and an STL export; our pipeline reads the shape from `r`."""
    m = re.search(r"```(?:python)?\n(.*?)(?:```|$)", text, re.DOTALL)
    code = (m.group(1) if m else text).strip()
    code = re.sub(r"^[ \t]*(?:cq\.)?exporters\.export\(.*\)[ \t]*$", "", code, flags=re.M).rstrip()
    if re.search(r"^result\s*=", code, re.M):
        code += "\n\nr = result\n"
    return code


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_tokens", type=int, default=4096)
    a = p.parse_args()
    data = load_data(a.data)
    idxs = select_indices(len(data), a.n, a.seed)
    prompts = [t2cq_prompt(description(data[i]["messages"][0]["content"])) for i in idxs]

    from vllm import LLM, SamplingParams
    t = time.time()
    llm = LLM(model=a.model, dtype="float16", gpu_memory_utilization=0.9, max_model_len=8192, seed=a.seed)
    load_s, t = time.time() - t, time.time()
    sp = SamplingParams(temperature=0.7, top_p=0.7, max_tokens=a.max_tokens, seed=a.seed, stop=["### Instruction:"])
    outs = llm.generate(prompts, sp)
    gen_s = time.time() - t
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for i, o in zip(idxs, outs):
            c = o.outputs[0]
            f.write(json.dumps({
                "idx": i, "uid": os.path.basename(data[i]["model_path"]).replace(".pth", ""), "draw": 0,
                "response": c.text, "code": adapt_code(c.text), "n_prompt_tokens": len(o.prompt_token_ids),
                "n_gen_tokens": len(c.token_ids), "finish_reason": c.finish_reason}, ensure_ascii=False) + "\n")
    json.dump({"settings": {**vars(a), "temperature": 0.7, "top_p": 0.7, "dtype": "float16"},
               "model_load_seconds": load_s, "generation_seconds": gen_s}, open(a.out + ".meta.json", "w"), indent=2)
    print(f"{a.model}: {len(outs)} prompts in {gen_s / 60:.1f} min")


if __name__ == "__main__":
    main()
