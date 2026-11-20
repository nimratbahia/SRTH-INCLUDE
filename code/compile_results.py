# C5. Compile results from train_pack/results (partial OK) + list missing runs
from google.colab import drive; drive.mount('/content/drive')
import json, re, sys, pathlib, importlib, numpy as np, pandas as pd
B = pathlib.Path('/content/drive/MyDrive/ISL_Paper3'); PK = B / 'train_pack'; R = PK / 'results'
sys.path.insert(0, str(PK)); import p3_train as P; importlib.reload(P)
A = ['bilstm', 'transformer', 'stgcn', 'srth']; Bm = ['srth_noNorm', 'srth_noCross', 'srth_noAdv', 'srth_noDom']
tasks = P.task_list(['P-OFF', 'P-RUN']) + P.task_list(['P-LOSO'], models=A, n_signers=11) + P.task_list(['P-LOSO'], models=Bm, n_signers=11)
rows = []
odd = [f.name for f in R.glob('*.json') if not re.match(r'(P-[A-Z]+)_f(\d+)_(.+)_s(\d+)$', f.stem)]; print('skipped odd files:', odd)
for f in [f for f in R.glob('*.json') if re.match(r'(P-[A-Z]+)_f(\d+)_(.+)_s(\d+)$', f.stem)]:
    p, fo, m, s = re.match(r'(P-[A-Z]+)_f(\d+)_(.+)_s(\d+)$', f.stem).groups(); r = json.load(open(f))
    rows.append(dict(protocol=p, fold=int(fo), model=m, seed=int(s), acc=r.get('test_acc'), top5=r.get('test_top5'), f1=r.get('test_macro_f1'),
                     n_test=r.get('n_test'), params=r.get('params'), epochs=r.get('epochs'), minutes=r.get('minutes')))
df = pd.DataFrame(rows); df.to_csv(B / 'results_all.csv', index=False)
have = {(r.protocol, r.fold, r.model, r.seed) for r in df.itertuples()}
miss = [t for t in tasks if tuple(t) not in have]
print(len(df), 'of', len(tasks), 'runs done |', len(miss), 'missing')
print('missing by worker (WID):', pd.Series([i % 6 for i, t in enumerate(tasks) if tuple(t) not in have]).value_counts().sort_index().to_dict())
print('missing by protocol/model:'); print(pd.Series([f'{t[0]} {t[2]}' for t in miss]).value_counts().to_string())
print('GPU minutes per run (median by model):', df.groupby('model').minutes.median().round(1).to_dict())
for p in ['P-OFF', 'P-RUN']:
    d = df[df.protocol == p]
    print(f'\n== {p} (mean ± SD over seeds) =='); print(d.groupby('model').agg(n=('acc', 'size'), acc=('acc', 'mean'), acc_sd=('acc', 'std'), f1=('f1', 'mean'), f1_sd=('f1', 'std'), params=('params', 'first')).round(4).to_string())
d = df[df.protocol == 'P-LOSO']
if len(d):
    fm = d.groupby(['model', 'fold']).agg(acc=('acc', 'mean'), f1=('f1', 'mean'), n=('n_test', 'first')).reset_index()
    print('\n== P-LOSO (fold mean over seeds; then mean over folds and test-size-weighted) ==')
    print(fm.groupby('model').apply(lambda g: pd.Series(dict(folds=len(g), acc=g.acc.mean(), acc_w=np.average(g.acc, weights=g.n), f1=g.f1.mean()))).round(4).to_string())
pd.DataFrame(miss, columns=['protocol', 'fold', 'model', 'seed']).to_csv(B / 'results_missing.csv', index=False)
print('\nsaved results_all.csv, results_missing.csv')
