"""How much does printability vary between B0's k=8 samples of the same training prompt?

Basis for "printability is set by the prompt": 741 of 986 prompts are printable 8/8, 223 are 0/8, 22 mixed.
Also: thin-wall depth (how much larger the print would have to be for each thin sample to clear 0.45 mm).

  python analysis/prompt_determinism.py --labels work/m2/labels_v2.jsonl --samples runs/m2_train_k8.jsonl \
      --out results/analysis/per_prompt.csv
"""
import argparse
import hashlib
import json

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--labels", required=True, help="build_dpo_pairs.py label output (labels_v2.jsonl)")
ap.add_argument("--samples", required=True, help="k=8 B0 samples (m2_train_k8.jsonl)")
ap.add_argument("--out", default="per_prompt.csv")
a = ap.parse_args()
L=pd.DataFrame([json.loads(l) for l in open(a.labels)])
G=[json.loads(l) for l in open(a.samples)]
S=pd.DataFrame([{'idx':g['idx'],'draw':g['draw'],'code_h':hashlib.md5((g.get('code') or '').encode()).hexdigest(),'resp_len':len(g['response'])} for g in G])
df=L.merge(S,on=['idx','draw'],how='left')
for c in ['fab_ok_nosupport','fab_ok_support']: df[c]=df[c].astype(str).map({'True':True,'False':False})
df['cd']=pd.to_numeric(df.cd,errors='coerce')
print('rows',len(df),'prompts',df.idx.nunique())
print('gt_status',df.drop_duplicates('idx').gt_status.value_counts().to_dict())
print('status',df.status.value_counts().to_dict())
ok=df[df.status=='ok']
print('pass nosupport among ok %.1f, support %.1f'%(ok.fab_ok_nosupport.mean()*100, ok.fab_ok_support.mean()*100))
g=df.groupby('idx')
per=pd.DataFrame({'n':g.size(),'n_ok':g.apply(lambda x:(x.status=='ok').sum()),
  'n_pass':g.apply(lambda x:(x.fab_ok_nosupport==True).sum()),
  'n_fail':g.apply(lambda x:((x.status=='ok')&(x.fab_ok_nosupport==False)).sum()),
  'n_pass_sup':g.apply(lambda x:(x.fab_ok_support==True).sum()),
  'n_fail_sup':g.apply(lambda x:((x.status=='ok')&(x.fab_ok_support==False)).sum()),
  'n_unique_code':g.code_h.nunique(),'gt':g.gt_status.first()})
print('\npass count (nosupport) distribution over prompts:'); print(per.n_pass.value_counts().sort_index().to_dict())
mixed=per[(per.n_pass>0)&(per.n_fail>0)]
print('mixed prompts nosupport:',len(mixed),' with support:',((per.n_pass_sup>0)&(per.n_fail_sup>0)).sum())
print('mixed incl invalid as rejected:',((per.n_pass>0)&(per.n_pass<per.n)).sum())
print('\nunique code per prompt:',per.n_unique_code.value_counts().sort_index().to_dict())
print('mean unique codes %.2f'%per.n_unique_code.mean())
allfail=per[(per.n_ok>0)&(per.n_pass==0)]; allpass=per[per.n_pass==per.n]
print('\nall-fail prompts',len(allfail),'all-pass',len(allpass))
af=df[df.idx.isin(allfail.index)&(df.status=='ok')]
r=af.fab_reasons.str.split(';').explode(); print('all-fail reasons (% of samples):',(r[r!=''].value_counts()/len(af)*100).round(1).to_dict())
print('CD median: all-fail samples %.3f | all-pass samples %.3f'%(af.cd.median(), df[df.idx.isin(allpass.index)].cd.median()))
print('all-fail samples with CD<1 (close to GT): %.1f%%'%((af.cd<1).mean()*100))
print('unique codes: all-fail %.2f, all-pass %.2f, mixed %.2f'%(allfail.n_unique_code.mean(),allpass.n_unique_code.mean(),mixed.n_unique_code.mean()))
per.to_csv(a.out)
# pairs with CD margin: chosen pass, rejected fail, chosen cd <= rejected cd + delta
for delta in [0.5,1,2,1e9]:
    n=0
    for i,x in df[df.idx.isin(mixed.index)].groupby('idx'):
        p=x[x.fab_ok_nosupport==True]; f=x[(x.status=='ok')&(x.fab_ok_nosupport==False)]
        if (p.cd.min() <= f.cd.max()+delta): n+=1
    print('pairs w/ CD margin',delta,':',n)
print('finish',df.finish_reason.value_counts().to_dict())

print('\n--- thin-wall detail ---')
tw=df[(df.status=='ok')&df.fab_reasons.str.contains('thin_wall')]
print('n thin samples',len(tw)); print('wall_p05_mm quantiles',tw.wall_p05_mm.quantile([.1,.25,.5,.75,.9]).round(3).to_dict())
print('aspect (50/wall_p05) median %.0f'%(50/tw.wall_p05_mm).median())
for s in [75,100,150]:
    print(f'thin samples that would clear 0.45 mm at longest side {s} mm: %.1f%%'%((tw.wall_p05_mm*s/50>=0.45).mean()*100))
fp=allfail.index
x=df[df.idx.isin(fp)&(df.status=='ok')]
print('all-fail prompts: median of per-prompt max wall_p05 %.3f'%x.groupby('idx').wall_p05_mm.max().median())
# mixed prompts: how close to threshold
m=df[df.idx.isin(mixed.index)&(df.status=='ok')]
print('mixed prompts wall_p05 range per prompt (median of min/max):', m.groupby('idx').wall_p05_mm.min().median().round(3), m.groupby('idx').wall_p05_mm.max().median().round(3))
