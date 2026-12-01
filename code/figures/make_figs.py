import os as _os
ROOT = _os.environ.get('SRTH_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..', '..')))
OUT = _os.path.join(ROOT, 'figures', 'out'); [_os.makedirs(_os.path.join(OUT, _d), exist_ok=True) for _d in ('figs_ms', 'figs_ieee', 'figs_sr', 'figs_uais')]
"""Paper 4A revision figures built from the public repository data (keypoints, protocols, per-run results)."""
import json, glob, re, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); matplotlib.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42}); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
R = ROOT + ''; O = OUT + '/figs_ms'
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
C = dict(train='#2f6690', val='#f2a541', test='#c0392b', grey='#9aa5b1', light='#dbe7f1', srth='#c0392b', tr='#2f6690', gcn='#5b8db8', lstm='#9aa5b1')
p = pd.read_csv(f'{R}/protocols/include_protocols.csv'); p['category'] = p.word.str.split('/').str[0].str.replace('_', ' ')
z = np.load(f'{R}/data/kp_cache.npz', allow_pickle=True); X = z['X']; K = list(z['keys']); kidx = {k: i for i, k in enumerate(K)}
POSE_EDGES = [(7, 8), (7, 9), (9, 11), (8, 10), (10, 12), (0, 1), (0, 2), (1, 3), (2, 4), (5, 6)]
HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)]

def skel(ax, f, flip=True, lw=1.2, hc=('#c0392b', '#2f6690'), pc='#444', ms=1.5):
    """Draw one frame f (55,3) in image coordinates."""
    y = lambda v: -v if flip else v
    for a, b in POSE_EDGES:
        if f[a, 2] and f[b, 2]: ax.plot([f[a, 0], f[b, 0]], [y(f[a, 1]), y(f[b, 1])], c=pc, lw=lw)
    for s0, col in ((13, hc[0]), (34, hc[1])):
        h = f[s0:s0 + 21]
        if h[:, 2].sum() == 0: continue
        for a, b in HAND: ax.plot([h[a, 0], h[b, 0]], [y(h[a, 1]), y(h[b, 1])], c=col, lw=lw * 0.7)
        # connect hand to its nearest pose wrist
        w = min((11, 12), key=lambda j: np.hypot(*(f[j, :2] - h[0, :2])) if f[j, 2] else 9)
        if f[w, 2]: ax.plot([f[w, 0], h[0, 0]], [y(f[w, 1]), y(h[0, 1])], c=pc, lw=lw * 0.5, ls=':')
    ax.scatter(f[:13, 0][f[:13, 2] > 0], y(f[:13, 1][f[:13, 2] > 0]), s=ms, c=pc, zorder=3)
    ax.set_aspect('equal'); ax.axis('off')

# pick an expressive two-handed example: both hands present most of the time, large motion
both = (X[:, :, 13, 2] > 0) & (X[:, :, 34, 2] > 0)
mot = np.nan_to_num(np.abs(np.diff(X[:, :, [13, 34], :2], axis=1)).sum((1, 2, 3)))
hy = np.nan_to_num(np.where(X[:, :, [13, 34], 2] > 0, X[:, :, [13, 34], 1], 1)).mean((1, 2))
sh_y = np.nan_to_num(X[:, :, [7, 8], 1]).mean((1, 2))
score = both.mean(1) * mot * (hy < sh_y + 0.05)
cand = [i for i in np.argsort(-score)[:400] if both[i].mean() > 0.6] or list(np.argsort(-score)[:1])
EX = cand[0]; EXKEY = K[EX]; EXWORD = p.set_index('key').word[EXKEY].split('/')[-1]
print('example', EXKEY, EXWORD)

# ---------------- Figure 2: dataset overview (keypoint panel + statistics; photo panel added after Colab)
def fig_dataset():
    fig = plt.figure(figsize=(6.85, 4.6)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], wspace=0.35, hspace=0.95)
    ax = fig.add_subplot(gs[0, :]); cats = p.category.value_counts()
    ax.bar(range(len(cats)), cats.values, color=C['tr'])
    ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats.index, rotation=35, ha='right', fontsize=8)
    for i, v in enumerate(cats.values): ax.text(i, v + 8, str(v), ha='center', fontsize=8)
    ax.set_ylabel('Videos'); ax.set_title('(b) Videos per category (15 categories, 262 words, 4,284 videos)', loc='left', fontsize=8)
    ax = fig.add_subplot(gs[1, 0]); v = p.groupby('word').size().value_counts().sort_index(); ax.bar(v.index, v.values, color=C['gcn'])
    ax.set_xlabel('Videos per word'); ax.set_ylabel('Words'); ax.set_title('(c) Videos per word', loc='left', fontsize=8)
    ax = fig.add_subplot(gs[1, 1]); t = p.groupby('run_id').size().value_counts().sort_index(); t = t[t.index <= 6]
    ax.bar(t.index, t.values, color=C['val']); ax.set_xlabel('Takes per recording run'); ax.set_ylabel('Runs')
    ax.set_title('(d) Back-to-back takes', loc='left', fontsize=8)
    ax = fig.add_subplot(gs[1, 2]); s = p.groupby('signer_id').size().sort_values(ascending=False)
    ax.bar(range(len(s)), s.values, color=C['test']); ax.set_xticks(range(len(s))); ax.set_xticklabels(s.index, fontsize=8)
    ax.set_xlabel('Signer (anonymous ID)'); ax.set_ylabel('Videos'); ax.set_title('(e) Videos per signer', loc='left', fontsize=8)
    fig.savefig(f'{O}/Fig_dataset_stats.png', dpi=600, bbox_inches='tight'); fig.savefig(f'{O}/Fig_dataset_stats.pdf', bbox_inches='tight'); plt.close(fig)

# ---------------- Figure 3: processing stages for one video
def fig_processing():
    x = X[EX].copy(); T = len(x); ts = np.linspace(4, T - 5, 6).astype(int)
    fig = plt.figure(figsize=(6.85, 6.0)); gs = fig.add_gridspec(3, 6, height_ratios=[1.2, 1.2, 1.0], hspace=0.2, wspace=0.08)
    pts = x[ts][..., :2][x[ts][..., 2] > 0]; lo, hi = pts.min(0) - 0.03, pts.max(0) + 0.03
    for j, t in enumerate(ts):
        ax = fig.add_subplot(gs[0, j]); skel(ax, x[t], lw=1.4, ms=3); ax.set_xlim(lo[0], hi[0]); ax.set_ylim(-hi[1], -lo[1])
        ax.set_title(f'frame {t + 1}/64', fontsize=8)
        if j == 0: ax.text(-0.12, 0.5, '(a) MediaPipe\nkeypoints\n(image\ncoordinates)', transform=ax.transAxes, ha='right', va='center', fontsize=8)
    sh = (x[:, 7, :2] + x[:, 8, :2]) / 2; sw = np.nanmedian(np.linalg.norm(x[:, 7, :2] - x[:, 8, :2], axis=1))
    xn = x.copy(); xn[..., :2] = (x[..., :2] - sh[:, None]) / sw * x[..., 2:3]
    pts = xn[ts][..., :2][xn[ts][..., 2] > 0]; lo, hi = pts.min(0) - 0.15, pts.max(0) + 0.15
    for j, t in enumerate(ts):
        ax = fig.add_subplot(gs[1, j]); skel(ax, xn[t], lw=1.4, ms=3); ax.set_xlim(lo[0], hi[0]); ax.set_ylim(-hi[1], -lo[1])
        ax.plot([lo[0], hi[0]], [0, 0], c='#ccc', lw=0.5, zorder=0); ax.plot([0, 0], [-hi[1], -lo[1]], c='#ccc', lw=0.5, zorder=0)
        if j == 0: ax.text(-0.12, 0.5, '(b) Body-\nnormalised\n(shoulder centre,\nshoulder width = 1)', transform=ax.transAxes, ha='right', va='center', fontsize=8)
    for j, t in enumerate(ts):
        ax = fig.add_subplot(gs[2, j])
        for k, (s0, col) in enumerate(((13, '#c0392b'), (34, '#2f6690'))):
            h = x[t, s0:s0 + 21]
            if not h[:, 2].any(): continue
            sz = np.linalg.norm(h[9, :2] - h[0, :2]) + 1e-6; hh = (h[:, :2] - h[0, :2]) / sz + np.array([k * 2.4, 0])
            for a, b in HAND: ax.plot([hh[a, 0], hh[b, 0]], [-hh[a, 1], -hh[b, 1]], c=col, lw=1.0)
            ax.scatter(hh[:, 0], -hh[:, 1], s=2, c=col)
        ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-1.5, 3.9); ax.set_ylim(-2.6, 2.6)
        if j == 0: ax.text(-0.12, 0.5, '(c) Hand shapes\n(wrist origin,\nhand size = 1)', transform=ax.transAxes, ha='right', va='center', fontsize=8)
    fig.suptitle(f'Example word "{EXWORD.split(". ", 1)[-1]}": 64 resampled frames, 13 pose + 2 x 21 hand points', fontsize=8, y=0.95)
    fig.savefig(f'{O}/Fig_processing.png', dpi=600, bbox_inches='tight'); fig.savefig(f'{O}/Fig_processing.pdf', bbox_inches='tight'); plt.close(fig)

# ---------------- Figure 4: leakage - runs on the camera-counter timeline + signer x split
def fig_leakage():
    p['ctr'] = p.key.str.extract(r'MVI_(\d+)')[0].astype(float)
    words = (p[p.official_split == 'test'].groupby('word').run_id.nunique().sort_values(ascending=False).index[:4])
    fig = plt.figure(figsize=(6.85, 3.6)); gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.3)
    ax = fig.add_subplot(gs[0])
    for i, w in enumerate(words):
        d = p[p.word == w].sort_values('ctr'); xs = np.arange(len(d))
        for rid, g in d.groupby('run_id', sort=False):
            pos = xs[d.run_id.values == rid]
            ax.add_patch(Rectangle((pos.min() - 0.45, i - 0.35), pos.max() - pos.min() + 0.9, 0.7, fc='none', ec='#555', lw=0.6))
        ax.scatter(xs, [i] * len(d), c=[C[s] for s in d.official_split], s=26, zorder=3)
        ax.text(-1, i, w.split('/')[-1].split('. ', 1)[-1], ha='right', va='center', fontsize=8)
    ax.set_ylim(-0.7, len(words) - 0.3); ax.set_yticks([]); ax.set_xlabel('Videos of the word in camera-counter order', labelpad=2)
    ax.spines['left'].set_visible(False)
    for s in ('train', 'val', 'test'): ax.scatter([], [], c=C[s], s=20, label=s)
    ax.legend(ncol=3, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.16), fontsize=8)
    ax.set_title('(a) Recording runs (boxes) mix official train and test videos', loc='left', fontsize=8)
    ax = fig.add_subplot(gs[1]); M = pd.crosstab(p.signer_id, p.official_split)[['train', 'val', 'test']]
    im = ax.imshow(np.log10(M.values + 1), cmap='Blues', aspect='auto')
    for (i, j), v in np.ndenumerate(M.values): ax.text(j, i, v, ha='center', va='center', fontsize=8, color='white' if v > 300 else 'black')
    ax.set_xticks(range(3)); ax.set_xticklabels(M.columns); ax.set_yticks(range(len(M))); ax.set_yticklabels(M.index, fontsize=8)
    ax.set_ylabel('Signer'); ax.set_title('(b) Every signer is in train and test', loc='left', fontsize=8)
    fig.savefig(f'{O}/Fig_leakage.png', dpi=600, bbox_inches='tight'); fig.savefig(f'{O}/Fig_leakage.pdf', bbox_inches='tight'); plt.close(fig)

# ---------------- Figure 5: protocols schematic
def fig_protocols():
    fig, axs = plt.subplots(3, 1, figsize=(6.85, 3.3)); fig.subplots_adjust(hspace=0.9); rng = np.random.RandomState(3)
    sig = np.repeat(np.arange(6), [8, 6, 5, 4, 4, 3]); runs = np.repeat(np.arange(10), 3)[:len(sig)]
    titles = ['P-OFF: official random split (same signers and runs on both sides)', 'P-RUN: whole recording runs held out for test',
              'P-LOSO: one signer held out for test, next signer for validation']
    split_off = rng.choice(['train', 'val', 'test'], len(sig), p=[0.73, 0.08, 0.19])
    split_run = np.where(np.isin(runs, [1, 5, 8]), 'test', np.where(rng.rand(len(sig)) < 0.08, 'val', 'train'))
    split_lo = np.where(sig == 2, 'test', np.where(sig == 3, 'val', 'train'))
    for ax, t, sp in zip(axs, titles, (split_off, split_run, split_lo)):
        for i in range(len(sig)):
            ax.add_patch(Rectangle((i, 0), 0.9, 0.9, fc=C[sp[i]], ec='white', hatch={'train': '', 'val': '..', 'test': '//'}[sp[i]]))
        for sgn in range(6):
            ii = np.where(sig == sgn)[0]; ax.text(ii.mean() + 0.45, -0.45, f'S{sgn}', ha='center', fontsize=8, color='#555')
            ax.plot([ii.min() + 0.05, ii.max() + 0.85], [-0.12, -0.12], c='#999', lw=0.8)
        ax.set_xlim(-0.2, len(sig)); ax.set_ylim(-0.8, 1.0); ax.axis('off'); ax.set_title(t, loc='left', fontsize=8)
    for s in ('train', 'val', 'test'): axs[0].add_patch(Rectangle((0, 0), 0, 0, fc=C[s], hatch={'train': '', 'val': '..', 'test': '//'}[s], ec='white', label=s))
    axs[0].legend(ncol=3, frameon=False, loc='upper right', bbox_to_anchor=(1.0, 1.55), fontsize=8)
    fig.text(0.01, 0.01, 'Each square is one video; S = signer. Hatching: dots = validation, stripes = test.', fontsize=8, color='#555')
    fig.savefig(f'{O}/Fig_protocols.png', dpi=600, bbox_inches='tight'); fig.savefig(f'{O}/Fig_protocols.pdf', bbox_inches='tight'); plt.close(fig)

# ---------------- results-based figures
def runs():
    rows = []
    for f in glob.glob(f'{R}/results/runs/*.json'):
        m = re.match(r'(P-[A-Z]+)_f(\d+)_(.+)_s(\d+)$', f.split('/')[-1][:-5])
        if m: r = json.load(open(f)); rows.append(dict(protocol=m[1], fold=int(m[2]), model=m[3], seed=int(m[4]), keys=r['test_keys'], pred=r['test_pred']))
    return pd.DataFrame(rows)

def fig_errors(D):
    cat = dict(zip(p.key, p.category)); words = sorted(p.word.unique()); yk = dict(zip(p.key, [words.index(w) for w in p.word]))
    res = {}
    for prot in ('P-OFF', 'P-LOSO'):
        d = D[(D.protocol == prot) & (D.model == 'srth_noDom')]; acc = {}
        for _, r in d.iterrows():
            for k, q in zip(r['keys'], r['pred']): acc.setdefault(k, []).append(q == yk[k])
        res[prot] = pd.Series({k: np.mean(v) for k, v in acc.items()})
    df = pd.DataFrame({'cat': pd.Series(cat), 'off': res['P-OFF'], 'loso': res['P-LOSO']})
    g = df.groupby('cat').agg(off=('off', 'mean'), loso=('loso', 'mean')).dropna().sort_values('loso')
    fig = plt.figure(figsize=(6.85, 3.4)); gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.1], wspace=0.55)
    ax = fig.add_subplot(gs[0]); yy = np.arange(len(g))
    ax.hlines(yy, 100 * g.loso, 100 * g.off, color='#bbb', lw=2)
    ax.scatter(100 * g.off, yy, c=C['tr'], s=18, label='P-OFF', zorder=3); ax.scatter(100 * g.loso, yy, c=C['test'], s=18, label='P-LOSO', zorder=3)
    ax.set_yticks(yy); ax.set_yticklabels(g.index, fontsize=8); ax.set_xlabel('SRTH-Net accuracy (%)'); ax.legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(0.0, 1.0)); ax.set_xlim(45, 103)
    ax.set_title('(a) Accuracy by category', loc='left', fontsize=8)
    # most confused pairs under P-LOSO
    d = D[(D.protocol == 'P-LOSO') & (D.model == 'srth_noDom')]; cnt = {}
    for _, r in d.iterrows():
        for k, q in zip(r['keys'], r['pred']):
            t = yk[k]
            if q != t: cnt[(t, q)] = cnt.get((t, q), 0) + 1
    top = sorted(cnt.items(), key=lambda kv: -kv[1])[:10]
    lab = [f"{words[t].split('/')[-1].split('. ', 1)[-1]} → {words[q].split('/')[-1].split('. ', 1)[-1]}" for (t, q), _ in top]
    ax = fig.add_subplot(gs[1]); ax.barh(range(len(top))[::-1], [v / 3 for _, v in top], color=C['test'])
    ax.set_yticks(range(len(top))[::-1]); ax.set_yticklabels(lab, fontsize=8); ax.set_xlabel('Errors per seed (mean of 3)')
    ax.set_title('(b) Most frequent confusions, P-LOSO', loc='left', fontsize=8)
    fig.savefig(f'{O}/Fig_errors.png', dpi=600, bbox_inches='tight'); fig.savefig(f'{O}/Fig_errors.pdf', bbox_inches='tight'); plt.close(fig)
    return g, top, words

if __name__ == '__main__':
    fig_dataset(); fig_processing(); fig_leakage(); fig_protocols()
    D = runs(); g, top, words = fig_errors(D)
    print((100 * g).round(1).to_string())
    print([(words[t].split('/')[-1], words[q].split('/')[-1], v) for (t, q), v in top])
