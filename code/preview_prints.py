import glob, os, sys, numpy as np, pandas as pd, trimesh, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
models = sys.argv[1:] or ['B0', 'M1', 'M2_repair']
P = pd.read_csv('print_prompts.csv', dtype={'uid': str})
fig = plt.figure(figsize=(2.3 * len(P), 2.5 * len(models)))
for i, m in enumerate(models):
    ex = pd.read_csv(f'stl/{m}/export_{m}.csv', dtype=str).set_index('print_id')
    for j, pid in enumerate(P.print_id):
        ax = fig.add_subplot(len(models), len(P), i * len(P) + j + 1, projection='3d')
        f = glob.glob(f'stl/{m}/{pid}_{m}_*.stl')
        if f:
            me = trimesh.load(f[0], force='mesh')
            if len(me.faces) > 20000:
                me = me.simplify_quadric_decimation(face_count=20000) if hasattr(me, 'simplify_quadric_decimation') else me
            pc = Poly3DCollection(me.vertices[me.faces], alpha=1.0)
            n = me.face_normals; shade = 0.45 + 0.55 * np.clip(n @ np.array([0.3, -0.5, 0.8]) / 1.0, 0, 1)
            ok = ex.loc[pid, 'checker_nosupport'] == 'True'
            base = np.array([0.30, 0.55, 0.85]) if ok else np.array([0.85, 0.40, 0.35])
            pc.set_facecolor(np.clip(shade[:, None] * base, 0, 1)); pc.set_edgecolor('none'); ax.add_collection3d(pc)
            lo, hi = me.bounds; c = (lo + hi) / 2; r = (hi - lo).max() / 2
            ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
            reason = ex.loc[pid, 'checker_reasons'] if isinstance(ex.loc[pid, 'checker_reasons'], str) else ''
            ax.set_title(f"{pid} {'pass' if ok else 'fail'}\n{reason.replace(';', ', ')}", fontsize=8)
        else:
            ax.set_title(f'{pid} no output', fontsize=8)
        ax.view_init(25, -60); ax.set_axis_off()
    fig.text(0.005, 1 - (i + 0.5) / len(models), m, fontsize=12, weight='bold', va='center')
plt.tight_layout(rect=(0.04, 0, 1, 1)); out = 'preview_' + '_'.join(models) + '.png'
plt.savefig(out, dpi=110); print(out)
