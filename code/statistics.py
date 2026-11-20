# C6. Validation-based selection of the SRTH variant + statistics (run after C5)
import json, re, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
J = {f.stem: json.load(open(f)) for f in R.glob('*.json') if re.match(r'(P-[A-Z]+)_f(\d+)_(.+)_s(\d+)$', f.stem)}
k0 = next(iter(J)); print('JSON keys:', list(J[k0].keys()))
vk = [k for k, v in J[k0].items() if 'val' in k.lower() and isinstance(v, (int, float))]
print('validation fields:', vk)
rows = []
for st, r in J.items():
    p, fo, m, s = re.match(r'(P-[A-Z]+)_f(\d+)_(.+)_s(\d+)$', st).groups()
    d = dict(stem=st, protocol=p, fold=int(fo), model=m, seed=int(s), acc=r['test_acc'], f1=r['test_macro_f1'], n=r.get('n_test'))
    d.update({k: r[k] for k in vk}); rows.append(d)
D = pd.DataFrame(rows)
SR = ['srth', 'srth_noNorm', 'srth_noCross', 'srth_noAdv', 'srth_noDom']
if vk:
    V = D[D.model.isin(SR) & (D.protocol != 'P-OFF')].groupby(['protocol', 'model'])[vk[0]].mean().unstack(0)
    V['mean'] = V.mean(1); print('\nVALIDATION score by variant (P-RUN, P-LOSO):'); print(V.round(4).to_string())
    SEL = V['mean'].idxmax(); print('SELECTED BY VALIDATION:', SEL)
else:
    SEL = None; print('NO VALIDATION FIELD STORED - selection by validation not possible from JSON')
ref = SEL or 'srth'
# --- LOSO: per-signer accuracy (fold = held-out signer), Wilcoxon over 11 signers, Holm
F = D[D.protocol == 'P-LOSO'].groupby(['fold', 'model']).acc.mean().unstack(1)
print('\nLOSO per-signer accuracy (mean of seeds):'); print((F * 100).round(1).to_string())
others = [m for m in F.columns if m != ref]
pv = [wilcoxon(F[ref], F[m]).pvalue for m in others]
ph = multipletests(pv, method='holm')[1]
print(f'\nWilcoxon {ref} vs others over 11 signers (Holm):')
for m, p, q in zip(others, pv, ph): print(f'  {m:13s} diff {100 * (F[ref] - F[m]).mean():+.2f} pts  p={p:.4f}  p_holm={q:.4f}  wins {int((F[ref] > F[m]).sum())}/11')
# --- P-RUN and P-OFF: paired bootstrap over test videos (seed-averaged correctness)
P.FULL = PK; X, meta = P.load_data(); y = dict(zip(meta.key, meta.y))
def corr(p, m):
    c = [np.array([y[k] == q for k, q in zip(J[s]['test_keys'], J[s]['test_pred'])], float) for s in D.stem[(D.protocol == p) & (D.model == m)]]
    return np.mean(c, 0)
rng = np.random.RandomState(0)
for p in ['P-OFF', 'P-RUN']:
    a = corr(p, ref); idx = rng.randint(0, len(a), (2000, len(a)))
    print(f'\n{p}: {ref} acc {100 * a.mean():.2f} [95% CI {100 * np.percentile(a[idx].mean(1), 2.5):.2f}, {100 * np.percentile(a[idx].mean(1), 97.5):.2f}]')
    for m in [x for x in D.model.unique() if x != ref]:
        b = corr(p, m); d = (a - b)[idx].mean(1)
        print(f'  vs {m:13s} diff {100 * (a - b).mean():+.2f} pts  95% CI [{100 * np.percentile(d, 2.5):+.2f}, {100 * np.percentile(d, 97.5):+.2f}]')
# --- leakage drop table
T = D.groupby(['protocol', 'model']).acc.mean().unstack(0) * 100
T['drop_OFF_to_RUN'] = T['P-OFF'] - T['P-RUN']; T['drop_OFF_to_LOSO'] = T['P-OFF'] - T['P-LOSO']
print('\nAccuracy (%) and drop from official split:'); print(T.round(2).to_string())
T.to_csv(B / 'results_protocol_drop.csv'); F.to_csv(B / 'results_loso_per_signer.csv')
print('\nsaved results_protocol_drop.csv, results_loso_per_signer.csv')
