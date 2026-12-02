"""Usage: python code/reextract_lenient.py <in.jsonl> <out.jsonl>

Lenient code extraction for adapters whose responses open a ```python fence but stop (EOS) before
closing it (M1 learned the code-only, no-closing-fence ending from the train_high SFT data).
Identical to common.extract_code whenever the fence is closed, so B0 is unchanged."""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import extract_code

def extract_code_lenient(resp):
    c = extract_code(resp)
    if c != resp:
        return c
    post = resp.split('</think>')[-1] if '</think>' in resp else resp
    m = re.search(r'```python\n(.*)', post, re.DOTALL)
    if m:
        return m.group(1).replace('```', '').strip()
    return ''   # no code at all (e.g. response ends after the reasoning)

if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]
    rows = [json.loads(l) for l in open(src)]
    for r in rows:
        r['code'] = extract_code_lenient(r['response'])
    with open(dst, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    print(sum(bool(r['code']) for r in rows), 'of', len(rows), 'with code')
