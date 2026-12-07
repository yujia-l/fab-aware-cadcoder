"""Are the thin-wall failures plates whose thickness the description itself asks for?

For thin-wall samples whose prompt states one length/width/height triple, compare the measured thinnest
wall with the smallest stated dimension (both at the 50 mm print scale).

  python analysis/plate_check.py --labels work/m2/labels_v2.jsonl --samples runs/m2_train_k8.jsonl
"""
import argparse
import json
import re

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--labels", required=True)
ap.add_argument("--samples", required=True)
a = ap.parse_args()
L=pd.DataFrame([json.loads(l) for l in open(a.labels)])
G={ (g['idx'],g['draw']):g for g in map(json.loads,open(a.samples))}
tw=L[(L.status=='ok')&L.fab_reasons.str.contains('thin_wall')].copy()
num=r'([0-9]*\.?[0-9]+)'
pat=re.compile(r'length of '+num+r'[^,]*?,\s*(?:a )?width of '+num+r'[^,]*?,\s*(?:and )?(?:a )?height of '+num)
res=[]
for _,r in tw.iterrows():
    g=G[(r.idx,r.draw)]; p=g['prompt']
    m=pat.findall(p)
    n_ext=len(re.findall(r'\.extrude\(',g['code'] or ''))
    if len(m)!=1: res.append((None,n_ext)); continue
    d=sorted(map(float,m[0])); res.append((d[0]/d[2]*50, n_ext))
tw['pred_thick']=[a for a,_ in res]; tw['n_ext']=[b for _,b in res]
s=tw.dropna(subset=['pred_thick'])
print('thin samples',len(tw),'single-triple parsed',len(s))
ratio=s.wall_p05_mm/s.pred_thick
print('wall_p05 / (min stated dim scaled) quantiles', ratio.quantile([.1,.25,.5,.75,.9]).round(2).to_dict())
plate=(ratio>0.7)&(ratio<1.3)
print('plate-like (thin = smallest overall dim): %.1f%%'%(plate.mean()*100))
print('extrude count among plate-like:',s[plate].n_ext.value_counts().sort_index().head(6).to_dict())
print('single extrude & plate-like: %.1f%% of parsed thin samples'%(((s.n_ext==1)&plate).mean()*100))
pl=s[plate&(s.n_ext==1)]
print('plate-like prompts',pl.idx.nunique(),'samples',len(pl),'| all thin-fail prompts',tw.idx.nunique(),'parsed prompts',s.idx.nunique())
