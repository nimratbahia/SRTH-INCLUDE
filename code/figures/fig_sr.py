import os as _os
ROOT = _os.environ.get('SRTH_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..', '..')))
OUT = _os.path.join(ROOT, 'figures', 'out'); [_os.makedirs(_os.path.join(OUT, _d), exist_ok=True) for _d in ('figs_ms', 'figs_ieee', 'figs_sr', 'figs_uais')]
"""IEEE THMS figure set: 7.16 in double-column width, Arial-metric >= 8 pt, patterns/markers in addition to colour."""
import json, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); matplotlib.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 1.0, 'xtick.major.width': 1.0, 'ytick.major.width': 1.0, 'hatch.linewidth': 1.0, 'lines.linewidth': 1.2, 'patch.linewidth': 1.0})
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import make_figs as M, fig_real as FR
O = OUT + '/figs_sr'; W = 7.16
import os; os.makedirs(O, exist_ok=True)
_raw_img = FR.img
def _masked(k, t):
    im = _raw_img(k, t).copy(); H, Wd = im.shape[:2]; f = X[K.index(k)][t]
    face = f[:7]; face = face[face[:, 2] > 0, :2]
    if len(face):
        x0, y0 = face.min(0); x1, y1 = face.max(0); cx, cy = (x0 + x1) / 2 * Wd, (y0 + y1) / 2 * H
        r = max((x1 - x0) * Wd, (y1 - y0) * H) * 1.25 + 0.035 * H
        a, b = int(max(0, cy - r * 1.15)), int(min(H, cy + r * 0.95)); c, d = int(max(0, cx - r * 0.9)), int(min(Wd, cx + r * 0.9))
        im[a:b, c:d] = 0.55 * 255 if im.dtype != float else 0.55
    return im
# FR.img = _masked  (masking removed at author's request)
p = M.p; C = M.C; X = M.X; K = M.K; G = FR.G; D = FR.D
def save(fig, name, raster=False):
    fig.savefig(f'{O}/{name}.png', dpi=300 if raster else 600)
    if not raster: fig.savefig(f'{O}/{name}.pdf')
    plt.close(fig)

# ---- Fig 2 dataset: 2 words x 4 signers + 3 statistics panels
def fig_dataset():
    fig = plt.figure(figsize=(W, 3.8))
    words = ['Seasons/61. Summer', 'Seasons/63. Winter']
    gs = fig.add_gridspec(2, 1, height_ratios=[1.3, 1], hspace=0.55, left=0.08, right=0.995, top=0.88, bottom=0.2)
    top = gs[0].subgridspec(1, 8, wspace=0.05); bot = gs[1].subgridspec(1, 3, width_ratios=[2.1, 1, 1], wspace=0.38)
    for wi, w in enumerate(words):
        for c, k in enumerate(G['samples'][w][:4]):
            ax = fig.add_subplot(top[0, wi * 4 + c]); ax.axis('off')
            tt = min((int(q.split('__t')[1][:2]) for q in glob.glob(f'{D}/{k}__t*.jpg')), key=lambda v: abs(v - 32))
            im = FR.img(k, tt); H, Wd = im.shape[:2]; f = X[K.index(k)][tt]; pp = f[f[:, 2] > 0, :2]
            cx = np.median(pp[:, 0]) * Wd; w2 = 0.36 * H
            ax.imshow(im); ax.set_xlim(max(0, cx - w2), min(Wd, cx + w2)); ax.set_ylim(H, 0)
            ax.set_title(f'signer {G["signer"][k]}', fontsize=8, pad=2)
            if c == 0: ax.text(0.0, 1.22, FR.nice(w), transform=ax.transAxes, fontsize=8, weight='bold')
    fig.text(0.01, 0.975, 'a  Two words from the Seasons category, each signed by four signers (middle frame of each video)', fontsize=8, fontweight='bold')
    ax = fig.add_subplot(bot[0, 0]); cats = p.category.value_counts()
    ax.bar(range(len(cats)), cats.values, color=C['tr'], edgecolor='black', lw=1.0)
    ax.set_xticks(range(len(cats))); ax.set_xticklabels([c.replace('Means of Transportation', 'Transport').replace('Days and Time', 'Days/Time') for c in cats.index], rotation=55, ha='right', fontsize=8)
    ax.set_ylabel('Videos'); ax.set_title('b  Videos per category', loc='left', fontsize=8, fontweight='bold')
    ax = fig.add_subplot(bot[0, 1]); t = p.groupby('run_id').size().value_counts().sort_index(); t = t[t.index <= 6]
    ax.bar(t.index, t.values, color=C['val'], edgecolor='black', lw=1.0, hatch='//'); ax.set_xlabel('Takes per run'); ax.set_ylabel('Runs'); ax.set_xticks(range(1, 7))
    ax.set_title('c  Back-to-back takes', loc='left', fontsize=8, fontweight='bold')
    ax = fig.add_subplot(bot[0, 2]); s = p.groupby('signer_id').size().sort_values(ascending=False)
    ax.bar(range(len(s)), s.values, color=C['test'], edgecolor='black', lw=1.0); ax.set_xticks(range(len(s))); ax.set_xticklabels(s.index, fontsize=8)
    ax.set_xlabel('Signer'); ax.set_ylabel('Videos'); ax.set_title('d  Videos per signer', loc='left', fontsize=8, fontweight='bold')
    save(fig, 'Fig1', raster=True)

# ---- Fig 3 leakage with marker shapes
MK = dict(train='o', val='s', test='^')
def fig_leakage():
    p['ctr'] = p.key.str.extract(r'MVI_(\d+)')[0].astype(float)
    words = (p[p.official_split == 'test'].groupby('word').run_id.nunique().sort_values(ascending=False).index[:4])
    fig = plt.figure(figsize=(W, 2.6)); gs = fig.add_gridspec(1, 2, width_ratios=[1.7, 1], wspace=0.25, left=0.1, right=0.98, top=0.88, bottom=0.28)
    ax = fig.add_subplot(gs[0])
    for i, w in enumerate(words):
        d = p[p.word == w].sort_values('ctr'); xs = np.arange(len(d))
        for rid in d.run_id.unique():
            pos = xs[d.run_id.values == rid]
            ax.add_patch(Rectangle((pos.min() - 0.45, i - 0.35), pos.max() - pos.min() + 0.9, 0.7, fc='none', ec='#555', lw=1.0))
        for sp in ('train', 'val', 'test'):
            m = d.official_split.values == sp; ax.scatter(xs[m], [i] * m.sum(), c=C[sp], marker=MK[sp], s=22, zorder=3, edgecolors='black', linewidths=0.8)
        ax.text(-1, i, FR.nice(w), ha='right', va='center', fontsize=8)
    ax.set_ylim(-0.7, len(words) - 0.3); ax.set_yticks([]); ax.set_xlabel('Videos of the word in camera-counter order', labelpad=2); ax.spines['left'].set_visible(False)
    for sp in ('train', 'val', 'test'): ax.scatter([], [], c=C[sp], marker=MK[sp], s=22, edgecolors='black', linewidths=0.8, label=sp)
    ax.legend(ncol=3, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.22), fontsize=8)
    ax.set_title('a  Recording runs (boxes) mix training and test videos', loc='left', fontsize=8, fontweight='bold')
    ax = fig.add_subplot(gs[1]); Mx = pd.crosstab(p.signer_id, p.official_split)[['train', 'val', 'test']]
    ax.imshow(np.log10(Mx.values + 1), cmap='Greys', aspect='auto', vmax=4)
    for (i, j), v in np.ndenumerate(Mx.values): ax.text(j, i, v, ha='center', va='center', fontsize=8, color='white' if v > 300 else 'black')
    ax.set_xticks(range(3)); ax.set_xticklabels(Mx.columns); ax.set_yticks(range(len(Mx))); ax.set_yticklabels(Mx.index, fontsize=8)
    ax.set_ylabel('Signer'); ax.set_title('b  Every signer is in training and test', loc='left', fontsize=8, fontweight='bold')
    save(fig, 'Fig2')

# ---- Fig 4 processing: 3 rows
def fig_processing():
    k = M.EXKEY; ts = [8, 18, 28, 40, 50, 60]; x = X[M.EX].copy()
    fig = plt.figure(figsize=(W, 3.5)); gs = fig.add_gridspec(3, 6, height_ratios=[1.35, 1.25, 0.75], hspace=0.12, wspace=0.05, left=0.13, right=0.995, top=0.95, bottom=0.01)
    sh = (x[:, 7, :2] + x[:, 8, :2]) / 2; sw = np.nanmedian(np.linalg.norm(x[:, 7, :2] - x[:, 8, :2], axis=1))
    xn = x.copy(); xn[..., :2] = (x[..., :2] - sh[:, None]) / sw * x[..., 2:3]
    pts = xn[ts][..., :2][xn[ts][..., 2] > 0]; lo, hi = pts.min(0) - 0.15, pts.max(0) + 0.15
    for j, t in enumerate(ts):
        ax = fig.add_subplot(gs[0, j]); FR.overlay(ax, k, t, crop=False)
        pp = x[t][x[t][:, 2] > 0, :2]; H, Wd = FR.img(k, t).shape[:2]; cx = np.median(pp[:, 0]) * Wd; w2 = 0.42 * H
        ax.set_xlim(max(0, cx - w2), min(Wd, cx + w2)); ax.set_ylim(H, 0); ax.set_title(f'frame {t + 1}/64', fontsize=8, pad=2)
        ax = fig.add_subplot(gs[1, j]); M.skel(ax, xn[t], lw=1.1, ms=2); ax.set_xlim(lo[0], hi[0]); ax.set_ylim(-hi[1], -lo[1])
        ax.plot([lo[0], hi[0]], [0, 0], c='#ccc', lw=1.0, zorder=0); ax.plot([0, 0], [-hi[1], -lo[1]], c='#ccc', lw=1.0, zorder=0)
        ax = fig.add_subplot(gs[2, j])
        for kk, (s0, col, ls) in enumerate(((13, '#c0392b', '-'), (34, '#2f6690', '--'))):
            h = x[t, s0:s0 + 21]
            if not h[:, 2].any(): continue
            sz = np.linalg.norm(h[9, :2] - h[0, :2]) + 1e-6; hh = (h[:, :2] - h[0, :2]) / sz + np.array([kk * 2.4, 0])
            for a, b in M.HAND: ax.plot([hh[a, 0], hh[b, 0]], [-hh[a, 1], -hh[b, 1]], c=col, lw=1.0, ls=ls)
        ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-1.5, 3.9); ax.set_ylim(-2.6, 2.6)
    for r, lab in enumerate(['a  Frames with\nMediaPipe\nkeypoints', 'b  Body-\nnormalised\n(shoulder\nwidth = 1)', 'c  Hand shapes\n(hand size = 1)']):
        fig.text(0.005, [0.78, 0.42, 0.12][r], lab, fontsize=8, va='center')
    save(fig, 'Fig6', raster=True)

# ---- Fig 6 results: (a) accuracy by protocol, (b) per signer
def fig_results():
    R = ROOT + '/results'
    A = pd.read_csv(f'{R}/results_all.csv'); L = pd.read_csv(f'{R}/results_loso_per_signer.csv').set_index('fold')
    n = p.groupby('signer_id').size()
    Mm = [('bilstm', 'BiLSTM', '#c8ced6', '', 's'), ('stgcn', 'ST-GCN', '#5b8db8', '//', '^'), ('transformer', 'Transformer', '#2f6690', '..', 'D'), ('srth_noDom', 'SRTH-Net', '#c0392b', 'xx', 'o')]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.7), gridspec_kw=dict(width_ratios=[1, 1.25], wspace=0.25, left=0.07, right=0.99, top=0.84, bottom=0.2))
    ax = axs[0]; w = 0.2
    for j, (m, lab, c, h, mk) in enumerate(Mm):
        mu, sd = [], []
        for prot in ('P-OFF', 'P-RUN'):
            a = 100 * A[(A.protocol == prot) & (A.model == m)].acc; mu.append(a.mean()); sd.append(a.std())
        mu.append(100 * np.average(L[m].values, weights=n.loc[L.index].values))
        x = np.arange(3) + (j - 1.5) * w
        ax.bar(x, mu, w, color=c, hatch=h, edgecolor='black', lw=1.0, label=lab)
        ax.errorbar(x[:2], mu[:2], yerr=sd[:2], fmt='none', ecolor='black', capsize=2, lw=1.0)
    ax.set_xticks(range(3)); ax.set_xticklabels(['P-OFF', 'P-RUN', 'P-LOSO\n(weighted)']); ax.set_ylim(0, 100); ax.set_ylabel('Test accuracy (%)')
    ax.set_title('a  Accuracy by protocol', loc='left', fontsize=8, fontweight='bold')
    fig.legend(*ax.get_legend_handles_labels(), ncol=4, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.0))
    ax = axs[1]; order = n.sort_values(ascending=False).index
    for m, lab, c, h, mk in Mm:
        ax.plot(range(len(order)), 100 * L.loc[order, m].values, marker=mk, c=c if m != 'bilstm' else '#8a94a0', lw=1.1, ms=4, mec='black', mew=0.8, ls='-' if m == 'srth_noDom' else '--' if m == 'transformer' else ':' if m == 'stgcn' else '-.')
    ax.set_xticks(range(len(order))); ax.set_xticklabels([f'{s}\n({n[s]})' for s in order], fontsize=8)
    ax.set_xlabel('Held-out signer (videos)'); ax.set_ylabel('P-LOSO accuracy (%)'); ax.set_ylim(45, 102)
    ax.set_title('b  Accuracy on each unseen signer', loc='left', fontsize=8, fontweight='bold')
    save(fig, 'Fig3')

# ---- Fig 7 errors (marker shapes)
def fig_errors():
    Dd = M.runs(); cat = dict(zip(p.key, p.category)); words = sorted(p.word.unique()); yk = dict(zip(p.key, [words.index(w) for w in p.word]))
    res = {}
    for prot in ('P-OFF', 'P-LOSO'):
        d = Dd[(Dd.protocol == prot) & (Dd.model == 'srth_noDom')]; acc = {}
        for _, r in d.iterrows():
            for k, q in zip(r['keys'], r['pred']): acc.setdefault(k, []).append(q == yk[k])
        res[prot] = pd.Series({k: np.mean(v) for k, v in acc.items()})
    df = pd.DataFrame({'cat': pd.Series(cat), 'off': res['P-OFF'], 'loso': res['P-LOSO']})
    g = df.groupby('cat').agg(off=('off', 'mean'), loso=('loso', 'mean')).dropna().sort_values('loso')
    fig = plt.figure(figsize=(W, 3.0)); gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.1], wspace=0.62, left=0.19, right=0.99, top=0.84, bottom=0.14)
    ax = fig.add_subplot(gs[0]); yy = np.arange(len(g))
    ax.hlines(yy, 100 * g.loso, 100 * g.off, color='#bbb', lw=2)
    ax.scatter(100 * g.off, yy, c=C['tr'], marker='o', s=18, label='P-OFF', zorder=3, edgecolors='black', linewidths=0.8)
    ax.scatter(100 * g.loso, yy, c=C['test'], marker='^', s=22, label='P-LOSO', zorder=3, edgecolors='black', linewidths=0.8)
    ax.set_yticks(yy); ax.set_yticklabels(g.index, fontsize=8); ax.set_xlabel('SRTH-Net accuracy (%)'); fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(0.19, 1.0), ncol=2); ax.set_xlim(45, 103)
    ax.set_title('a  Accuracy by category', loc='left', fontsize=8, fontweight='bold')
    d = Dd[(Dd.protocol == 'P-LOSO') & (Dd.model == 'srth_noDom')]; cnt = {}
    for _, r in d.iterrows():
        for k, q in zip(r['keys'], r['pred']):
            t = yk[k]
            if q != t: cnt[(t, q)] = cnt.get((t, q), 0) + 1
    top = sorted(cnt.items(), key=lambda kv: -kv[1])[:10]
    lab = [f"{FR.nice(words[t])} → {FR.nice(words[q])}" for (t, q), _ in top]
    ax = fig.add_subplot(gs[1]); ax.barh(range(len(top))[::-1], [v / 3 for _, v in top], color=C['test'], edgecolor='black', lw=1.0, hatch='//')
    ax.set_yticks(range(len(top))[::-1]); ax.set_yticklabels(lab, fontsize=8); ax.set_xlabel('Errors per seed (mean of 3)')
    ax.set_title('b  Most frequent confusions, P-LOSO', loc='left', fontsize=8, fontweight='bold')
    save(fig, 'Fig4')

# ---- Fig 8 Grad-CAM (line styles)
def fig_gradcam():
    ts = [0, 8, 16, 24, 32, 40, 48, 56]
    fig = plt.figure(figsize=(W, 4.9)); sf = fig.subfigures(2, 1, hspace=0.02)
    for r, tag in enumerate(('correct', 'wrong')):
        e = G['ex'][tag]; k = e['key']; cams = np.array(e['cams']); sal = np.array(e['sal']); cams = cams / (cams.max() + 1e-9)
        gs = sf[r].add_gridspec(2, 8, height_ratios=[1.35, 0.8], hspace=0.3, wspace=0.04, left=0.07, right=0.995, top=0.9, bottom=0.12)
        for j, t in enumerate(ts):
            ax = sf[r].add_subplot(gs[0, j]); FR.overlay(ax, k, t, sal=sal); ax.set_title(f'frame {t + 1}', fontsize=8, pad=2)
        ax = sf[r].add_subplot(gs[1, :])
        for c, (lab, col, ls) in enumerate(zip(('hand stream 1', 'hand stream 2', 'body-relational stream'), ('#c0392b', '#2f6690', '#333'), ('-', '--', ':'))):
            ax.plot(np.arange(1, 65), cams[c], c=col, lw=1.4, ls=ls, label=lab)
        ax.set_xlim(1, 64); ax.set_ylim(0, 1.05); ax.set_xlabel('frame', fontsize=8, labelpad=1); ax.set_ylabel('Grad-CAM', fontsize=8)
        ax.legend(fontsize=8, ncol=3, loc='upper right', frameon=False, bbox_to_anchor=(1, 1.25))
        for t in ts: ax.axvline(t + 1, c='#ddd', lw=1.0, zorder=0)
        top = ', '.join(f'{FR.nice(w)} {pq:.2f}' for w, pq in e['top'])
        verdict = 'correct' if FR.nice(e['pred']) == FR.nice(e['word']) else 'misclassified'
        sf[r].suptitle(f'{"ab"[r]}  Unseen signer {G["signer"][k]}, true word "{FR.nice(e["word"])}": {verdict}. Top-3 scores: {top}', fontsize=8, weight='bold', x=0.01, ha='left', y=0.99)
    save(fig, 'Fig5', raster=True)

if __name__ == '__main__':
    fig_dataset(); fig_leakage(); fig_processing(); fig_results(); fig_errors(); fig_gradcam(); print('ok')
