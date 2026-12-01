import os, sys, subprocess, pathlib, zipfile, glob, json, time
os.chdir('/content')
if not os.path.exists('SRTH-INCLUDE'): subprocess.run(['git', 'clone', '-q', 'https://github.com/nimratbahia/SRTH-INCLUDE.git'], check=True)
dl = None
if not os.path.exists('Seasons.zip'):
    dl = subprocess.Popen(['wget', '-q', '-O', 'Seasons.zip', 'https://zenodo.org/records/4010759/files/Seasons_1of1.zip?download=1'])
sys.path.insert(0, '/content/SRTH-INCLUDE/code')
import numpy as np, pandas as pd, torch, cv2, p3_train as P
P.FULL = pathlib.Path('/content/SRTH-INCLUDE/data')
X, meta = P.load_data(); print('data', X.shape, P.DEV)
NET = {}; _ev = P.evaluate
def ev(net, model, Xs, y, bs=256): NET['net'] = net; return _ev(net, model, Xs, y, bs)
P.evaluate = ev
FOLD, MODEL = 2, 'srth_noDom'
t0 = time.time(); r = P.train_one(X, meta, 'P-LOSO', FOLD, MODEL, 0)
print('trained', round(time.time() - t0), 's  test acc', round(r['test_acc'], 4), 'epochs', r['epochs'])
net = NET['net']; net.eval()
words = list(meta.word.astype('category').cat.categories)
acts = {}
def hook(k):
    def f(m, i, o): o.retain_grad(); acts[k] = o
    return f
hs = [net.tc[k].register_forward_hook(hook(k)) for k in range(3)]
Xt = torch.tensor(X, device=P.DEV)
def explain(i):
    x = Xt[i:i + 1].clone().requires_grad_(True)
    logit, _ = net(P.prep(MODEL, x)); pr = torch.softmax(logit, 1)[0]; c = int(pr.argmax())
    net.zero_grad(); logit[0, c].backward()
    cams = []
    for k in range(3):
        A, G = acts[k][0], acts[k].grad[0]
        cams.append(torch.relu((G.mean(1, keepdim=True) * A).sum(0)).detach().cpu().numpy())
    sal = (x.grad[0, ..., :2] * x[0, ..., :2]).abs().sum(-1).detach().cpu().numpy() if x.grad is not None else np.zeros((64, 55))
    top = pr.topk(3); return c, [(words[int(j)], float(p)) for p, j in zip(top.values, top.indices)], np.stack(cams), sal
pos = {k: i for i, k in enumerate(meta.key)}; te = np.array([pos[k] for k in r['test_keys']])
pred = np.array(r['test_pred']); yt = meta.y.values[te]
sea = [j for j, i in enumerate(te) if meta.word.iloc[i].startswith('Seasons')]
print('Seasons test:', [(meta.key.iloc[te[j]].split('__')[-1], meta.word.iloc[te[j]], words[pred[j]]) for j in sea])
ok = [j for j in sea if pred[j] == yt[j]]; bad = [j for j in sea if pred[j] != yt[j]]
win_bad = [j for j in bad if 'Winter' in meta.word.iloc[te[j]] and 'cold' in words[pred[j]]]
jb = (win_bad or bad)[0]
same = [j for j in ok if yt[j] == yt[jb]]
jo = (same or ok)[0]
EX = {}
for tag, j in (('correct', jo), ('wrong', jb)):
    i = te[j]; c, top, cams, sal = explain(i)
    EX[tag] = dict(key=meta.key.iloc[i], word=meta.word.iloc[i], pred=words[c], top=top, cams=cams.tolist(), sal=sal.tolist())
    print(tag, EX[tag]['key'], EX[tag]['word'], '->', top)
for h in hs: h.remove()
# ---- frames
if dl: dl.wait()
print('zip MB', os.path.getsize('Seasons.zip') // 2**20)
z = zipfile.ZipFile('Seasons.zip'); mem = {}
for n in z.namelist():
    p = pathlib.PurePosixPath(n)
    if p.suffix.lower() in ('.mov', '.mp4', '.avi'): mem[(p.parent.name.replace(' ', '_'), p.stem)] = n
def frames(key, ts, W=480):
    _, cat, w, stem = key.split('__'); n = mem[(w, stem)]
    z.extract(n, '/content/vid'); cap = cv2.VideoCapture('/content/vid/' + n)
    N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); idx = np.linspace(0, N - 1, 64).round().astype(int)
    out = []
    for t in ts:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx[t])); okk, f = cap.read()
        h = int(f.shape[0] * W / f.shape[1]); out.append(cv2.resize(f, (W, h)))
    return out
OUT = pathlib.Path('/content/fig4a_out'); OUT.mkdir(exist_ok=True)
# dataset samples: one video per signer for 4 Seasons words, plus the preprocessing example (Summer MVI_5420) and Grad-CAM videos
samples = {}
for w in ['Seasons/61. Summer', 'Seasons/62. Spring', 'Seasons/63. Winter', 'Seasons/64. Fall', 'Seasons/65. Season']:
    g = meta[meta.word == w]
    for s in g.signer.unique()[:6]: samples.setdefault(w, []).append(g[g.signer == s].key.iloc[0])
need = {k: [32] for v in samples.values() for k in v}
need['Seasons_1of1__Seasons__61._Summer__MVI_5420'] = [8, 18, 28, 40, 50, 60]
for e in EX.values(): need[e['key']] = list(range(0, 64, 4))
for k, ts in need.items():
    try:
        for t, f in zip(ts, frames(k, ts)): cv2.imwrite(str(OUT / f'{k}__t{t:02d}.jpg'), f, [cv2.IMWRITE_JPEG_QUALITY, 88])
    except Exception as ex: print('skip', k, ex)
json.dump(dict(fold=FOLD, test_acc=r['test_acc'], samples=samples, ex=EX, signer={k: int(meta.signer[meta.key == k].iloc[0]) for k in need}), open(OUT / 'gradcam.json', 'w'))
subprocess.run(['zip', '-qrj', '/content/fig4a_out.zip', str(OUT)])
print('files', len(list(OUT.iterdir())), 'zip KB', os.path.getsize('/content/fig4a_out.zip') // 1024)
from google.colab import drive
drive.mount('/content/drive')
tp = [p for p in glob.glob('/content/drive/MyDrive/train_pack') + glob.glob('/content/drive/MyDrive/*/train_pack') + glob.glob('/content/drive/MyDrive/*/*/train_pack')]
print('train_pack:', tp)
dst = pathlib.Path(tp[0] if tp else '/content/drive/MyDrive'); subprocess.run(['cp', '/content/fig4a_out.zip', str(dst)]); print('SAVED', dst / 'fig4a_out.zip')
