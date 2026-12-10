"""What if the part were printed larger than 50 mm? Re-apply checker v2's limits (wall >= 0.45 mm,
overhang width <= 5 mm, no floating body) at other print sizes, using the measurements taken at 50 mm
(walls and overhang widths scale linearly with print size).

B0 test outputs at 100 mm vs 50 mm: thin-wall failures halve (6.1% -> 3.1% of valid), but overhang
failures rise (2.0% -> 4.6%), so printable-without-supports only goes 89.8% -> 91.0%.

  python analysis/scale_sweep.py --per_sample results/B0/per_sample_B0_v2.csv [--labels work/m2/labels_v2.jsonl]
"""
import argparse
import json

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--per_sample", required=True, help="evaluate.py per-sample CSV (checker v2)")
ap.add_argument("--labels", default=None, help="optional: labels_v2.jsonl of the k=8 training samples")
a = ap.parse_args()
def sweep(wall, ow, nofloat, fits_ok, scales):
    rows=[]
    for s in scales:
        k=s/50
        thin = wall*k < 0.45
        over = ow*k > 5.0
        fl = ~nofloat
        ok_ns = ~thin & ~over & ~fl
        rows.append(dict(scale_mm=s, thin=thin.mean()*100, overhang=over.mean()*100, floating=fl.mean()*100,
                         pass_support=(~thin).mean()*100, pass_nosupport=ok_ns.mean()*100))
    return pd.DataFrame(rows).round(1)
scales=[25,50,75,100,150,200]
b=pd.read_csv(a.per_sample)
v=b[b.pred_wall_p05_mm.notna()]
tb=lambda s: s.astype(str).map({'True':True,'False':False})
print('B0 test (n=%d valid)'%len(v))
print(sweep(v.pred_wall_p05_mm.values, v.pred_overhang_max_width_mm.fillna(0).values, tb(v.pred_no_floating).values, None, scales).to_string(index=False))
print('check vs recorded at 50mm: nosupport %.1f'%(tb(v.pred_fab_ok_nosupport).mean()*100))
if a.labels:
    L=pd.DataFrame([json.loads(l) for l in open(a.labels)])
    L=L[L.status=='ok']
    print('\nM2 train samples (n=%d)'%len(L))
    print(sweep(L.wall_p05_mm.values, L.overhang_max_width_mm.fillna(0).values, L.no_floating.astype(bool).values, None, scales).to_string(index=False))
    print('check recorded nosupport %.1f'%(L.fab_ok_nosupport.mean()*100))
    # mixed prompts per scale
    for s in scales:
        k=s/50; L['ok']=(L.wall_p05_mm*k>=0.45)&(L.overhang_max_width_mm.fillna(0)*k<=5)&L.no_floating.astype(bool)
        g=L.groupby('idx').ok.agg(['sum','count']); print(s,'mm mixed prompts:',((g['sum']>0)&(g['sum']<g['count'])).sum())
