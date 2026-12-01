"""Build a tiny fake test set + fake predictions to exercise the pipeline on CPU."""
import sys; sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))
from common import extract_code
import json
import os

HDR = "import cadquery as cq\n"
GT = {
    "00000001": HDR + "part_1 = cq.Workplane('XY').rect(0.6, 0.375).extrude(0.075)\nr = part_1\n",
    "00000002": HDR + "r = cq.Workplane('XY').circle(0.375).circle(0.2).extrude(0.3)\n",
    "00000003": HDR + ("part_1 = cq.Workplane('XY').moveTo(0,0).lineTo(0.75,0).lineTo(0.75,0.1)"
                       ".lineTo(0.1,0.1).lineTo(0.1,0.5).lineTo(0,0.5).close().extrude(0.4)\nr = part_1\n"),
    "00000004": HDR + ("base = cq.Workplane('XY').box(0.75,0.5,0.1)\n"
                       "boss = cq.Workplane('XY').workplane(offset=0.05).circle(0.1).extrude(0.3)\n"
                       "r = base.union(boss).faces('>Z').workplane().hole(0.08)\n"),
    "00000005": HDR + "r = cq.Workplane('XY').box(0.75,0.75,0.75).edges('|Z').fillet(0.1)\n",
    # thin plate: 0.75 x 0.75 x 0.004 -> at 50 mm longest side, 0.27 mm thick -> thin wall
    "00000006": HDR + "r = cq.Workplane('XY').rect(0.75, 0.75).extrude(0.004)\n",
    # T-shape: a cap overhanging a thin stem -> needs supports in every orientation? (ok when flipped)
    "00000007": HDR + ("stem = cq.Workplane('XY').rect(0.1,0.1).extrude(0.5)\n"
                       "cap = cq.Workplane('XY').workplane(offset=0.5).rect(0.75,0.1).extrude(0.05)\n"
                       "r = stem.union(cap)\n"),
    # two separate floating bodies
    "00000008": HDR + ("a = cq.Workplane('XY').box(0.2,0.2,0.2)\n"
                       "b = cq.Workplane('XY').box(0.2,0.2,0.2).translate((0.5,0,0.4))\n"
                       "r = a.add(b)\n"),
    "00000009": HDR + "r = cq.Workplane('XY').sphere(0.375)\n",
    "00000010": HDR + "r = cq.Workplane('XZ').circle(0.05).revolve(360, (0.3,0,0), (0.3,1,0))\n",
}

PRED = {  # what a "model" outputs for each uid
    "00000001": GT["00000001"],                                          # exact
    "00000002": GT["00000002"].replace("0.3)", "0.33)"),                 # 10% taller
    "00000003": GT["00000003"].replace("extrude(0.4)", "extrude(0.4"),   # syntax error
    "00000004": HDR + "while True:\n    pass\n",                         # timeout
    "00000005": HDR + "x = cq.Workplane('XY').box(1,1,1)\n",            # no r
    "00000006": GT["00000006"],                                          # valid, thin wall
    "00000007": GT["00000007"],                                          # valid, overhang
    "00000008": GT["00000008"],                                          # valid, multi-body
    "00000009": HDR + "r = cq.Workplane('XY').box(0.75,0.75,0.75).scale(2)\n",  # non-existent .scale()
    "00000010": GT["00000010"],                                          # torus
}

os.makedirs("data", exist_ok=True)
os.makedirs("runs", exist_ok=True)
data = [{"messages": [{"role": "user", "content": f"Please ... description {u}"},
                      {"role": "assistant", "content": c}], "model_path": f"{u}.pth"} for u, c in GT.items()]
json.dump(data, open("data/fake_test.json", "w"), indent=1)
with open("runs/fake_preds.jsonl", "w") as f:
    for i, (u, c) in enumerate(PRED.items()):
        resp = "<think>...</think>\n\\boxed{```python\n" + c + "```}"
        f.write(json.dumps({"idx": i, "uid": u, "draw": 0, "response": resp, "code": extract_code(resp),
                            "finish_reason": "stop", "n_gen_tokens": 100}) + "\n")
print("ok")
