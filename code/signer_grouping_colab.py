# S1. Signer labels for all INCLUDE videos: cluster recording runs by face (counts only; faces stay PRIVATE)
import re, random, numpy as np, pandas as pd, cv2, pathlib
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
FULL = pathlib.Path('/content/drive/MyDrive/ISL_Paper3/full'); PRIVF = FULL / 'PRIVATE_do_not_share'
sd = sp_df.copy()
sd['word'] = sd.path.str.split('/').str[:2].str.join('/')
sd['num'] = sd.path.str.extract(r'MVI_(\d+)', expand=False).astype(int)
sd = sd.sort_values(['word', 'num', 'path'])
sd['run'] = (sd.groupby('word').num.diff().fillna(99) > 2).cumsum()
v = log[['key', 'joinkey']].merge(sd[['joinkey', 'path', 'split', 'word', 'run']], on='joinkey', how='inner')
F = {}
for k in v.key:
    z = np.load(PRIVF / 'cues' / f'{k}.npz', allow_pickle=True)
    if z['face'].size: F[k] = z['face']
v = v[v.key.isin(F)].reset_index(drop=True)
E = np.stack([F[k] for k in v.key])
runs = v.groupby('run').indices
rid = list(runs); R = np.stack([E[i].mean(0) / np.linalg.norm(E[i].mean(0)) for i in runs.values()])
print('videos with face:', len(v), '| runs:', len(R))
# within-run consistency: each video vs its run mean
rm = dict(zip(rid, R)); within = np.array([E[i] @ rm[r] for i, r in enumerate(v.run)])
print('video-to-own-run cosine: p1 %.3f p5 %.3f median %.3f' % tuple(np.percentile(within, [1, 5, 50])))
sweep = {}
for k in range(4, 16):
    lab = AgglomerativeClustering(n_clusters=k, metric='cosine', linkage='average').fit_predict(R)
    sweep[k] = (round(float(silhouette_score(R, lab, metric='cosine')), 3), lab, np.bincount(lab).min())
print('k: silhouette (smallest cluster runs):', {k: (s, int(mn)) for k, (s, _, mn) in sweep.items()})
K = max(sweep, key=lambda k: sweep[k][0]); lab = sweep[K][1]
cent = np.stack([R[lab == c].mean(0) / np.linalg.norm(R[lab == c].mean(0)) for c in range(K)])
sims = R @ cent.T; own = sims[np.arange(len(R)), lab]; sims[np.arange(len(R)), lab] = -1; margin = own - sims.max(1)
print('best k =', K, '| runs with margin < 0.05 (review):', int((margin < 0.05).sum()))
run_sig = pd.DataFrame({'run': rid, 'signer': lab, 'margin': margin.round(3)})
v = v.merge(run_sig, on='run')
print(pd.crosstab(v.signer, v.split).assign(runs=run_sig.signer.value_counts().sort_index()).to_string())
print('words per signer:', v.groupby('signer').word.nunique().to_dict())
v[['key', 'path', 'split', 'word', 'run', 'signer']].to_csv(FULL / 'signer_index_auto.csv', index=False)
run_sig.to_csv(FULL / 'run_signer_auto.csv', index=False)
SH = PRIVF / 'contact_sheets_full'; SH.mkdir(exist_ok=True)
for c in range(K):
    mem = list(v.key[v.signer == c]); pick = random.Random(0).sample(mem, min(12, len(mem)))
    tiles = [t for t in (cv2.imread(str(PRIVF / 'face_crops' / f'{k}.jpg')) for k in pick) if t is not None]
    if tiles: cv2.imwrite(str(SH / f'signer_{c}_runs{int((run_sig.signer == c).sum())}.jpg'), np.hstack(tiles))
low = run_sig[run_sig.margin < 0.05].sort_values('margin')
for _, r in low.head(40).iterrows():
    mem = list(v.key[v.run == r.run])[:4]
    tiles = [t for t in (cv2.imread(str(PRIVF / 'face_crops' / f'{k}.jpg')) for k in mem) if t is not None]
    if tiles: cv2.imwrite(str(SH / f'review_run{r.run}_signer{r.signer}.jpg'), np.hstack(tiles))
print('saved signer_index_auto.csv, run_signer_auto.csv; PRIVATE sheets in', SH)