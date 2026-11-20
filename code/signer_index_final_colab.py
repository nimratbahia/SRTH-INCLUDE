# U1. (standalone) Final signer index + fix training script + smoke test + start P-OFF/P-RUN runs
from google.colab import drive
drive.mount('/content/drive', force_remount=True)
import pathlib, sys, importlib, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
FULL = pathlib.Path('/content/drive/MyDrive/ISL_Paper3/full'); PRIVF = FULL / 'PRIVATE_do_not_share'
# --- 1. final signer index: 11 verified signers (all different); fix 4 mixed-person runs, run 529 stays
idx = pd.read_csv(FULL / 'signer_index_auto.csv'); rs = pd.read_csv(FULL / 'run_signer_auto.csv')
mixed = [int(r) for r in rs.run[rs.margin < 0.05] if int(r) != 529]
print('mixed runs:', mixed)
def face(k):
    z = np.load(PRIVF / 'cues' / f'{k}.npz', allow_pickle=True); return z['face']
with ThreadPoolExecutor(32) as ex: E = np.stack(list(ex.map(face, idx.key)))
keep = ~idx.run.isin(mixed)
cent = np.stack([E[(idx.signer == s) & keep].mean(0) for s in range(11)]); cent /= np.linalg.norm(cent, axis=1, keepdims=True)
idx['mixed_run'] = idx.run.isin(mixed).astype(int); moved = 0
for i in idx.index[idx.mixed_run == 1]:
    new = int(np.argmax(cent @ E[i])); moved += int(new != idx.signer[i]); idx.loc[i, 'signer'] = new
for r in mixed: print('run', r, '->', idx.signer[idx.run == r].tolist())
idx.to_csv(FULL / 'signer_index_final.csv', index=False)
print('videos moved:', moved); print(pd.crosstab(idx.signer, idx.split).to_string())
# --- 2. patch label dtype bug in p3_train.py
code = pathlib.Path('/content/drive/MyDrive/ISL_Paper3/code'); f = code / 'p3_train.py'; s = f.read_text()
s = s.replace("y = torch.tensor(meta.y.values)", "y = torch.tensor(meta.y.values.astype(np.int64))")
s = s.replace("meta['y'] = meta.word.astype('category').cat.codes", "meta['y'] = meta.word.astype('category').cat.codes.astype(np.int64)")
f.write_text(s); sys.path.insert(0, str(code))
import p3_train as P; importlib.reload(P)
print('device', P.DEV)
# --- 3. smoke test (2 epochs) then full runs
P.HP['epochs'] = 2
X, meta = P.load_data(); print(X.shape, meta.y.max() + 1, 'classes', meta.signer.nunique(), 'signers')
for mdl in ['bilstm', 'transformer', 'stgcn', 'srth']:
    r = P.train_one(X, meta, 'P-RUN', 0, mdl, 0)
    print('SMOKE', mdl, round(r['test_acc'], 3), r['n_train'], r['n_val'], r['n_test'], r['params'], r['minutes'], 'min')
for fold in range(11):
    sp = P.protocol_split(meta, 'P-LOSO', fold); print('LOSO fold', fold, {k: len(v) for k, v in sp.items()})
P.HP['epochs'] = 80
P.run(P.task_list(['P-OFF', 'P-RUN']))
