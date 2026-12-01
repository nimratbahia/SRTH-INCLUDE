import os as _os
ROOT = _os.environ.get('SRTH_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..', '..')))
OUT = _os.path.join(ROOT, 'figures', 'out'); [_os.makedirs(_os.path.join(OUT, _d), exist_ok=True) for _d in ('figs_ms', 'figs_ieee', 'figs_sr', 'figs_uais')]
"""Figures from real INCLUDE frames + Grad-CAM (data from Colab: fig4a_out/)."""
import json, glob, numpy as np, matplotlib
matplotlib.use('Agg'); matplotlib.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42}); import matplotlib.pyplot as plt
from matplotlib.image import imread
import make_figs as M
D = ROOT + '/results/gradcam'; O = OUT + '/figs_ms'
G = json.load(open(f'{D}/gradcam.json'))
K = list(M.K); X = M.X
def img(k, t): return imread(f'{D}/{k}__t{t:02d}.jpg')   # PIL reads JPEG as RGB
def overlay(ax, k, t, sal=None, crop=True):
    im = img(k, t); H, W = im.shape[:2]; f = X[K.index(k)][t]
    ax.imshow(im); ax.axis('off')
    for a, b in M.POSE_EDGES:
        if f[a, 2] and f[b, 2]: ax.plot([f[a, 0] * W, f[b, 0] * W], [f[a, 1] * H, f[b, 1] * H], c='w', lw=0.8, alpha=.9)
    for s0, col in ((13, '#ff4136'), (34, '#39a0ff')):
        h = f[s0:s0 + 21]
        if h[:, 2].any():
            for a, b in M.HAND: ax.plot([h[a, 0] * W, h[b, 0] * W], [h[a, 1] * H, h[b, 1] * H], c=col, lw=0.7)
    if sal is not None:
        s = np.array(sal[t]); s = s / (np.max(sal) + 1e-9); m = f[:, 2] > 0
        ax.scatter(f[m, 0] * W, f[m, 1] * H, s=1 + 45 * s[m], c=s[m], cmap='plasma', vmin=0, vmax=1, edgecolors='k', linewidths=0.2, zorder=5)
    if crop:
        p = f[f[:, 2] > 0, :2]; cx = np.median(p[:, 0]) * W; w = 0.62 * H * 0.75
        ax.set_xlim(max(0, cx - w / 2), min(W, cx + w / 2)); ax.set_ylim(H, 0)

def nice(w): return w.split('/')[-1].split('. ', 1)[-1]

# ---------- dataset photographs (Fig. 2a) + statistics
def fig_photos():
    words = ['Seasons/61. Summer', 'Seasons/62. Spring', 'Seasons/63. Winter', 'Seasons/64. Fall']
    cols = 4; fig, axs = plt.subplots(len(words), cols, figsize=(5.6, 6.0))
    for r, w in enumerate(words):
        ks = G['samples'][w][:cols]
        for c in range(cols):
            ax = axs[r, c]; ax.axis('off')
            if c < len(ks):
                k = ks[c]; tt = min((int(q.split('__t')[1][:2]) for q in glob.glob(f'{D}/{k}__t*.jpg')), key=lambda v: abs(v - 32))
                im = img(k, tt); H, W = im.shape[:2]; f = X[K.index(k)][tt]; p = f[f[:, 2] > 0, :2]
                cx = np.median(p[:, 0]) * W if len(p) else W / 2; w2 = 0.42 * H
                ax.imshow(im); ax.set_xlim(max(0, cx - w2), min(W, cx + w2)); ax.set_ylim(H, 0)
                ax.set_title(f'signer {G["signer"][k]}', fontsize=8, pad=2)
            if c == 0: ax.text(-0.06, 0.5, nice(w), transform=ax.transAxes, rotation=90, ha='right', va='center', fontsize=8, weight='bold')
    fig.suptitle('(a) The same word signed by different signers (middle frame of each video)', fontsize=8.5, x=0.02, ha='left', y=0.995)
    fig.subplots_adjust(wspace=0.04, hspace=0.18, left=0.06, right=0.995, top=0.95, bottom=0.005)
    fig.savefig(f'{O}/Fig_dataset_photos.png', dpi=600); fig.savefig(f'{O}/Fig_dataset_photos.pdf'); plt.close(fig)

# ---------- processing with real frames as first row
def fig_processing_real():
    k = M.EXKEY; ts = [8, 18, 28, 40, 50, 60]; x = X[M.EX].copy()
    fig, axs = plt.subplots(4, 6, figsize=(6.85, 6.6))
    for j, t in enumerate(ts):
        ax = axs[0, j]; ax.imshow(img(k, t)); ax.axis('off'); ax.set_title(f'frame {t + 1}/64', fontsize=8)
        p = x[t][x[t][:, 2] > 0, :2]; H, W = img(k, t).shape[:2]; cx = np.median(p[:, 0]) * W; w2 = 0.42 * H
        ax.set_xlim(max(0, cx - w2), min(W, cx + w2)); ax.set_ylim(H, 0)
        overlay(axs[1, j], k, t); axs[1, j].set_xlim(*axs[0, j].get_xlim()); axs[1, j].set_ylim(*axs[0, j].get_ylim())
    lab = ['(a) Video frames', '(b) MediaPipe\nkeypoints', '(c) Body-\nnormalised\n(shoulder width\n= 1)', '(d) Hand shapes\n(hand size = 1)']
    sh = (x[:, 7, :2] + x[:, 8, :2]) / 2; sw = np.nanmedian(np.linalg.norm(x[:, 7, :2] - x[:, 8, :2], axis=1))
    xn = x.copy(); xn[..., :2] = (x[..., :2] - sh[:, None]) / sw * x[..., 2:3]
    pts = xn[ts][..., :2][xn[ts][..., 2] > 0]; lo, hi = pts.min(0) - 0.15, pts.max(0) + 0.15
    for j, t in enumerate(ts):
        ax = axs[2, j]; M.skel(ax, xn[t], lw=1.3, ms=3); ax.set_xlim(lo[0], hi[0]); ax.set_ylim(-hi[1], -lo[1])
        ax.plot([lo[0], hi[0]], [0, 0], c='#ccc', lw=0.5, zorder=0); ax.plot([0, 0], [-hi[1], -lo[1]], c='#ccc', lw=0.5, zorder=0)
        ax = axs[3, j]
        for kk, (s0, col) in enumerate(((13, '#c0392b'), (34, '#2f6690'))):
            h = x[t, s0:s0 + 21]
            if not h[:, 2].any(): continue
            sz = np.linalg.norm(h[9, :2] - h[0, :2]) + 1e-6; hh = (h[:, :2] - h[0, :2]) / sz + np.array([kk * 2.4, 0])
            for a, b in M.HAND: ax.plot([hh[a, 0], hh[b, 0]], [-hh[a, 1], -hh[b, 1]], c=col, lw=1.0)
            ax.scatter(hh[:, 0], -hh[:, 1], s=2, c=col)
        ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-1.5, 3.9); ax.set_ylim(-2.6, 2.6)
    for r in range(4): axs[r, 0].text(-0.1, 0.5, lab[r], transform=axs[r, 0].transAxes, ha='right', va='center', fontsize=8)
    fig.suptitle(f'Example word "{M.EXWORD.split(". ", 1)[-1]}": 64 resampled frames, 13 pose + 2 x 21 hand points', fontsize=8, y=0.995)
    fig.subplots_adjust(wspace=0.05, hspace=0.12, left=0.13, right=0.995, top=0.95, bottom=0.01)
    fig.savefig(f'{O}/Fig_processing.png', dpi=600); fig.savefig(f'{O}/Fig_processing.pdf'); plt.close(fig)

# ---------- Grad-CAM
def fig_gradcam():
    ts = [0, 8, 16, 24, 32, 40, 48, 56]
    fig = plt.figure(figsize=(6.85, 7.0)); sf = fig.subfigures(2, 1, hspace=0.04)
    for r, tag in enumerate(('correct', 'wrong')):
        e = G['ex'][tag]; k = e['key']; cams = np.array(e['cams']); sal = np.array(e['sal'])
        cams = cams / (cams.max() + 1e-9)
        gs = sf[r].add_gridspec(2, 8, height_ratios=[1.3, 0.8], hspace=0.28, wspace=0.04, left=0.07, right=0.995, top=0.9, bottom=0.12)
        for j, t in enumerate(ts):
            ax = sf[r].add_subplot(gs[0, j]); overlay(ax, k, t, sal=sal); ax.set_title(f'frame {t + 1}', fontsize=8, pad=2)
        ax = sf[r].add_subplot(gs[1, :])
        for c, (lab, col) in enumerate(zip(('hand stream 1', 'hand stream 2', 'body-relational stream'), ('#c0392b', '#2f6690', '#555'))):
            ax.plot(np.arange(1, 65), cams[c], c=col, lw=1.3, label=lab)
        ax.set_xlim(1, 64); ax.set_ylim(0, 1.05); ax.set_xlabel('frame', fontsize=8, labelpad=1); ax.set_ylabel('Grad-CAM', fontsize=8)
        ax.tick_params(labelsize=8); ax.legend(fontsize=8, ncol=3, loc='upper right', frameon=False, bbox_to_anchor=(1, 1.18))
        for t in ts: ax.axvline(t + 1, c='#ddd', lw=0.6, zorder=0)
        top = ', '.join(f'{nice(w)} {p:.2f}' for w, p in e['top'])
        verdict = 'correct' if nice(e['pred']) == nice(e['word']) else 'misclassified'
        sf[r].suptitle(f'({"ab"[r]}) Unseen signer {G["signer"][k]}, true word "{nice(e["word"])}": {verdict}. Top-3 class scores: {top}',
                       fontsize=8, weight='bold', x=0.01, ha='left', y=0.99)
    fig.savefig(f'{O}/Fig_gradcam.png', dpi=600); fig.savefig(f'{O}/Fig_gradcam.pdf'); plt.close(fig)

if __name__ == '__main__':
    fig_photos(); fig_gradcam(); fig_processing_real(); print('ok')
