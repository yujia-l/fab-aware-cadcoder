"""Scale-removal diagnostic for the CD replication gap.

B0 multiplies every coordinate by the sketch scale factor, which the descriptions have already applied.
This rewrites every top-level literal assignment to a variable whose name contains "scale"
(e.g. `sketch_scale = 0.75`, `scale1 = 0.5806`) to 1.0 and changes nothing else.
Outputs without such an assignment are kept unchanged and counted.

  python code/scale_fix.py results/B0/b0_test1000.jsonl work/b0_scalefix.jsonl
"""
import json
import re
import sys

PAT = re.compile(r"^(\s*\w*scale\w*\s*=\s*)([0-9]*\.?[0-9]+)(\s*(#.*)?)$", re.M | re.I)

src, dst = sys.argv[1], sys.argv[2]
n = n_patched = n_vars = 0
with open(src) as f, open(dst, "w") as g:
    for line in f:
        r = json.loads(line)
        code, k = PAT.subn(lambda m: m.group(1) + "1.0" + m.group(3), r["code"] or "")
        n += 1
        n_patched += k > 0
        n_vars += k
        r["code"] = code
        g.write(json.dumps(r) + "\n")
print(f"{n} outputs; {n_patched} patched ({100*n_patched/n:.1f}%); {n_vars} scale variables set to 1.0")
