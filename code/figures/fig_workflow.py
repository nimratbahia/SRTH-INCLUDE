import os as _os
ROOT = _os.environ.get('SRTH_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..', '..')))
OUT = _os.path.join(ROOT, 'figures', 'out'); [_os.makedirs(_os.path.join(OUT, _d), exist_ok=True) for _d in ('figs_ms', 'figs_ieee', 'figs_sr', 'figs_uais')]
import matplotlib; matplotlib.use('Agg'); matplotlib.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'pdf.fonttype': 42})
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig = plt.figure(figsize=(6.85, 3.9)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 58); ax.axis('off')
def box(x0, y0, w, h, title, body, fc, ec):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle='round,pad=0.3,rounding_size=0.8', fc=fc, ec=ec, lw=0.9))
    ax.text(x0 + w / 2, y0 + h - 1.6, title, ha='center', va='top', fontsize=8, weight='bold', color=ec)
    ax.text(x0 + w / 2, y0 + h - 6.2, body, ha='center', va='top', fontsize=8, linespacing=1.2)
def arr(x1, y1, x2, y2): ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', color='#333', lw=0.9))
B, R, G = ('#eef3f8', '#2f6690'), ('#fdf2e9', '#c0392b'), ('#e5f4e4', '#2e7d32')
ax.text(1, 55.8, 'Stage 1: data and audit', fontsize=9, weight='bold', color='#333'); ax.text(1, 27.0, 'Stage 2: protocols and benchmark', fontsize=9, weight='bold', color='#333')
W, H = 18.4, 22
box(1, 31, W, H, '1. Data', '44 Zenodo\narchives\n4,284 videos\n262 words\nofficial splits', *B)
box(21.2, 31, W, H, '2. Keypoints', 'MediaPipe\npose + hands\n64 frames\n6 cloud\naccounts', *B)
box(41.4, 31, W, H, '3. Run audit', 'camera\ncounters\n1,345 runs\n93.6% of test\nshare a run', *R)
box(61.6, 31, W, H, '4. Signers', 'YuNet face\nFaceNet\nembedding\nclustering\nk = 11', *R)
box(81.0, 31, W, H, '5. Verification', 'contact\nsheets\nmixed runs\nfixed; index\nreleased', *R)
box(1, 2, W, H, '6. Protocols', 'P-OFF\nP-RUN\nP-LOSO\n(11 folds)', *G)
box(21.2, 2, W, H, '7. Models', 'BiLSTM\nTransformer\nST-GCN\nSRTH-Net\n+ 4 variants', *B)
box(41.4, 2, W, H, '8. Training', '312 runs\n3 seeds\nT4 GPUs\nvalidation-only\nselection', *B)
box(61.6, 2, W, H, '9. Analysis', 'accuracy, F1\nWilcoxon +\nHolm, bootstrap\nerrors\nGrad-CAM', *G)
box(81.0, 2, W, H, '10. Release', 'code, folds,\nrun IDs,\nsigner index,\nkeypoints,\nresults', *G)
for x in (19.8, 40.0, 60.2, 79.8): arr(x, 42, x + 1.1, 42); arr(x, 13, x + 1.1, 13)
arr(90.2, 30.6, 10.2, 24.6)
fig.savefig(OUT + '/figs_ms/Fig_workflow.png', dpi=600); fig.savefig(OUT + '/figs_ms/Fig_workflow.pdf'); print('ok')
