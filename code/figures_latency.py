# C7. Final signer table + figures + inference latency (run after C5, C6)
import time, subprocess, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, torch
FIG = B / 'figures'; FIG.mkdir(exist_ok=True)
# --- 1. final signer table (after mixed-run reassignment)
tab = meta.groupby('signer').agg(train=('split', lambda s: int((s == 'train').sum())), val=('split', lambda s: int((s == 'val').sum())),
                                 test=('split', lambda s: int((s == 'test').sum())), runs=('run', 'nunique'), words=('word', 'nunique'), videos=('key', 'size'))
print('FINAL SIGNER TABLE'); print(tab.to_string()); print('total runs', meta.run.nunique()); tab.to_csv(B / 'signer_table_final.csv')
# --- 2. figures
NM = {'bilstm': 'BiLSTM', 'stgcn': 'ST-GCN', 'transformer': 'Transformer', 'srth_noDom': 'SRTH-Net'}
L = D[D.protocol == 'P-LOSO'].groupby(['model', 'fold']).agg(acc=('acc', 'mean'), n=('n', 'first')).reset_index()
vals, errs = {}, {}
for m in NM:
    o = D[(D.protocol == 'P-OFF') & (D.model == m)].acc; r = D[(D.protocol == 'P-RUN') & (D.model == m)].acc; l = L[L.model == m]
    vals[m] = [100 * o.mean(), 100 * r.mean(), 100 * np.average(l.acc, weights=l.n)]; errs[m] = [100 * o.std(), 100 * r.std(), 0]
cols = ['#9aa5b1', '#5b8db8', '#2f6690', '#c0392b']
fig, ax = plt.subplots(figsize=(7, 3.6)); w = 0.2; xs = np.arange(3)
for i, m in enumerate(NM):
    ax.bar(xs + (i - 1.5) * w, vals[m], w, yerr=errs[m], capsize=2, label=NM[m], color=cols[i])
ax.set_xticks(xs); ax.set_xticklabels(['P-OFF (official)', 'P-RUN (run-disjoint)', 'P-LOSO (unseen signer, weighted)'])
ax.set_ylabel('Test accuracy (%)'); ax.set_ylim(40, 100); ax.legend(ncol=4, fontsize=8, loc='lower left', frameon=False)
ax.spines[['top', 'right']].set_visible(False); fig.tight_layout(); fig.savefig(FIG / 'fig1_protocols.png', dpi=300); fig.savefig(FIG / 'fig1_protocols.pdf')
order = tab.videos.sort_values(ascending=False).index
fig, ax = plt.subplots(figsize=(7, 3.4))
for i, m in enumerate(NM):
    ax.plot(range(len(order)), [100 * F.loc[s, m] for s in order], marker='o', ms=4, lw=1.2, label=NM[m], color=cols[i])
ax.set_xticks(range(len(order))); ax.set_xticklabels([f'{s}\n({tab.videos[s]})' for s in order], fontsize=7)
ax.set_xlabel('Held-out signer (videos)'); ax.set_ylabel('P-LOSO accuracy (%)'); ax.legend(ncol=4, fontsize=8, frameon=False)
ax.spines[['top', 'right']].set_visible(False); fig.tight_layout(); fig.savefig(FIG / 'fig2_per_signer.png', dpi=300); fig.savefig(FIG / 'fig2_per_signer.pdf')
print('figures saved to', FIG)
# --- 3. latency: one 64-frame video, keypoints -> logits (feature prep + forward), median of 100 after 10 warm-up
print('CPU:', subprocess.run("lscpu | grep 'Model name'", shell=True, capture_output=True, text=True).stdout.strip(), '| torch threads', torch.get_num_threads())
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')
x0 = torch.tensor(X[:1]); rows = []
for dev in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
    for m, n in NM.items():
        try:
            net = P.make(m, 262, 10).to(dev).eval(); xb = x0.to(dev); ts = []
            with torch.no_grad():
                for k in range(110):
                    if dev == 'cuda': torch.cuda.synchronize()
                    t = time.perf_counter(); net(P.prep(m, xb))
                    if dev == 'cuda': torch.cuda.synchronize()
                    if k >= 10: ts.append(1000 * (time.perf_counter() - t))
            rows.append(dict(device=dev, model=n, params_M=round(sum(p.numel() for p in net.parameters()) / 1e6, 2), ms_median=round(float(np.median(ts)), 2), ms_p90=round(float(np.percentile(ts, 90)), 2)))
        except Exception as e:
            rows.append(dict(device=dev, model=n, error=str(e)[:120]))
LT = pd.DataFrame(rows); print(LT.to_string()); LT.to_csv(B / 'latency.csv', index=False)
