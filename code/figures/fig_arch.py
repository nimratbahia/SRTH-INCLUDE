import os as _os
ROOT = _os.environ.get('SRTH_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..', '..')))
OUT = _os.path.join(ROOT, 'figures', 'out'); [_os.makedirs(_os.path.join(OUT, _d), exist_ok=True) for _d in ('figs_ms', 'figs_ieee', 'figs_sr', 'figs_uais')]
import numpy as np, matplotlib
matplotlib.use('Agg'); matplotlib.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'pdf.fonttype': 42})
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import make_figs as M
x = M.X[M.EX]; word = M.EXWORD.split('. ', 1)[-1]
FW, FH = 6.85, 4.4
fig = plt.figure(figsize=(FW, FH)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 64); ax.axis('off')
def box(x0, y0, w, h, t, fc='#eef3f8', ec='#2f6690', bold=False):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle='round,pad=0.3,rounding_size=0.8', fc=fc, ec=ec, lw=0.9))
    ax.text(x0 + w / 2, y0 + h / 2, t, ha='center', va='center', fontsize=8, weight='bold' if bold else 'normal', linespacing=1.15)
def arr(x1, y1, x2, y2, c='#333', ls='-'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', color=c, lw=0.9, ls=ls))
# input filmstrip (real sign keypoints)
ts = [8, 18, 28, 40]
pts = x[ts][..., :2][x[ts][..., 2] > 0]; lo, hi = pts.min(0) - 0.02, pts.max(0) + 0.02
for j, t in enumerate(ts):
    a = fig.add_axes([0.005 + j * 0.055, 0.6, 0.053, 0.3]); M.skel(a, x[t], lw=0.9, ms=1)
    a.set_xlim(lo[0], hi[0]); a.set_ylim(-hi[1], -lo[1])
ax.text(11.5, 60.5, f'Input: sign "{word}"\n64 frames of keypoints', ha='center', va='center', fontsize=8)
box(1, 18, 21, 15, 'Body normalisation\n+ hand-size\nnormalisation')
arr(11.5, 37.5, 11.5, 33.6)
ys = [52, 36, 20]; labs = ['Hand stream 1\n(43 / frame)', 'Hand stream 2\n(43 / frame)', 'Body-relational\nstream\n(36 / frame)']
for k, (y, lab) in enumerate(zip(ys, labs)):
    box(25, y - 5.5, 14, 11, lab); arr(22.4, 25.5, 24.6, y)
    box(42, y - 5.5, 14, 11, 'Linear + 2\ntemporal conv\n(k = 5, 128)'); arr(39.4, y, 41.6, y)
box(59, 32, 11, 24, 'Hand-to-\nhand\ncross-\nattention\n(4 heads)', fc='#fdf2e9', ec='#c0392b')
arr(56.4, 52, 58.6, 48); arr(56.4, 36, 58.6, 40)
box(73, 20, 11, 28, 'Fuse (256)\n+ 2-layer\ntemporal\ntransformer\n+ attention\npooling')
arr(70.4, 44, 72.6, 40); arr(56.4, 20, 72.6, 26)
box(87.5, 38, 12, 16, f'Word\nclassifier\n(262)\n"{word}"', fc='#e5f4e4', ec='#2e7d32', bold=True)
box(87.5, 12, 12, 20, 'Signer\nclassifier\nvia gradient\nreversal\n(training\nonly)', fc='#fdf2e9', ec='#c0392b')
arr(84.4, 40, 87.1, 44); arr(84.4, 26, 87.1, 22, c='#c0392b', ls='--')
ax.text(50, 4, 'Final SRTH-Net, 1.91M parameters. Dominant-hand canonicalisation was tested and removed (Section 6.3).', ha='center', fontsize=8, style='italic')
fig.savefig(OUT + '/figs_ms/Fig_architecture.png', dpi=600); fig.savefig(OUT + '/figs_ms/Fig_architecture.pdf'); print('ok')
