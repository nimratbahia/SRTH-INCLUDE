import os as _os
ROOT = _os.environ.get('SRTH_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..', '..')))
OUT = _os.path.join(ROOT, 'figures', 'out'); [_os.makedirs(_os.path.join(OUT, _d), exist_ok=True) for _d in ('figs_ms', 'figs_ieee', 'figs_sr', 'figs_uais')]
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); matplotlib.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
import matplotlib.pyplot as plt
R = ROOT + '/results'; O = OUT + '/figs_ms'
A = pd.read_csv(f'{R}/results_all.csv'); L = pd.read_csv(f'{R}/results_loso_per_signer.csv')
n = pd.read_csv(ROOT + '/protocols/include_protocols.csv').groupby('signer_id').size()
M = [('bilstm', 'BiLSTM', '#9aa5b1', ''), ('stgcn', 'ST-GCN', '#5b8db8', '//'), ('transformer', 'Transformer', '#2f6690', '..'), ('srth_noDom', 'SRTH-Net', '#c0392b', '')]
# ---- Fig 7: accuracy by protocol
fig, ax = plt.subplots(figsize=(6.85, 3.3)); w = 0.2
for j, (m, lab, c, h) in enumerate(M):
    mu, sd = [], []
    for prot in ('P-OFF', 'P-RUN'):
        a = 100 * A[(A.protocol == prot) & (A.model == m)].acc; mu.append(a.mean()); sd.append(a.std())
    acc = L.set_index('fold')[m]; mu.append(100 * np.average(acc.values, weights=n.loc[acc.index].values)); sd.append(0)
    x = np.arange(3) + (j - 1.5) * w
    ax.bar(x, mu, w, color=c, hatch=h, edgecolor='black', lw=0.5, label=lab)
    ax.errorbar(x[:2], mu[:2], yerr=sd[:2], fmt='none', ecolor='black', capsize=2, lw=0.8)
ax.set_xticks(range(3)); ax.set_xticklabels(['P-OFF (official)', 'P-RUN (run-disjoint)', 'P-LOSO (unseen signer,\nweighted)'])
ax.set_ylim(40, 103); ax.set_ylabel('Test accuracy (%)'); ax.legend(ncol=4, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.12))
fig.tight_layout(); fig.savefig(f'{O}/Fig_accuracy.pdf'); fig.savefig(f'{O}/Fig_accuracy.png', dpi=600); plt.close(fig)
# ---- Fig 8: per-signer
order = n.sort_values(ascending=False).index
fig, ax = plt.subplots(figsize=(6.85, 3.2))
for (m, lab, c, _), mk in zip(M, 'sd^o'):
    v = 100 * L.set_index('fold').loc[order, m]
    ax.plot(range(len(order)), v.values, marker={'s': 's', 'd': '^', '^': 'D', 'o': 'o'}[mk], c=c, lw=1.3, ms=4, label=lab)
ax.set_xticks(range(len(order))); ax.set_xticklabels([f'{s}\n({n[s]})' for s in order])
ax.set_xlabel('Held-out signer (number of videos)'); ax.set_ylabel('P-LOSO accuracy (%)'); ax.legend(ncol=4, frameon=False, loc='upper left')
ax.set_ylim(45, 104); fig.tight_layout(); fig.savefig(f'{O}/Fig_per_signer.pdf'); fig.savefig(f'{O}/Fig_per_signer.png', dpi=600); plt.close(fig)
print('ok')
