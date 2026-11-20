"""Paper 3 training: INCLUDE keypoints, protocols P-OFF / P-RUN / P-LOSO, baselines + proposed SRTH-Net.
Resumable: one JSON per (protocol, fold, model, seed) in FULL/results. Usage in Colab:
    import p3_train as P; P.run(tasks=P.task_list(['P-OFF','P-RUN']), account=0, n_accounts=1)
"""
import json, math, time, random, pathlib
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score

FULL = pathlib.Path('/content/drive/MyDrive/ISL_Paper3/full')
OUT = FULL / 'results'
POSE_IDX = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]   # nose, eyes, ears, mouth, shoulders, elbows, wrists
NOSE, LSH, RSH = 0, 7, 8                                       # positions inside POSE_IDX
T = 64
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
MODELS = ['bilstm', 'transformer', 'stgcn', 'srth', 'srth_noNorm', 'srth_noCross', 'srth_noAdv', 'srth_noDom']
HP = dict(epochs=80, patience=15, bs=64, lr=1e-3, wd=1e-2, ls=0.1, adv_w=0.1)

# ---------------------------------------------------------------- data
def _resample(J):
    idx = np.linspace(0, len(J) - 1, T).round().astype(int)
    out = np.zeros((T, J.shape[1], 3), np.float32)
    out[..., :2] = np.nan_to_num(J[idx]); out[..., 2] = ~np.isnan(J[idx, :, 0])
    return out

def load_data():
    cache = FULL / 'kp_cache.npz'
    meta = pd.read_csv(FULL / 'signer_index_auto.csv')            # key, path, split, word, run, signer
    final = FULL / 'signer_index_final.csv'                        # written after manual verification (merge map)
    if final.exists():
        meta = meta.drop(columns='signer').merge(pd.read_csv(final)[['key', 'signer']], on='key')
    if cache.exists():
        z = np.load(cache, allow_pickle=True); X, keys = z['X'], list(z['keys'])
    else:
        X, keys = [], []
        for k in meta.key:
            z = np.load(FULL / 'keypoints' / f'{k}.npz', allow_pickle=True)
            P = z['pose'].astype(np.float32)[:, POSE_IDX, :2]
            H = z['hands'].astype(np.float32)[..., :2].reshape(len(P), 42, 2)
            X.append(_resample(np.concatenate([P, H], 1))); keys.append(k)
        X = np.stack(X); np.savez_compressed(cache, X=X, keys=np.array(keys))
    meta = meta.set_index('key').loc[keys].reset_index()
    meta['y'] = meta.word.astype('category').cat.codes.astype(np.int64)
    return X, meta

def protocol_split(meta, protocol, fold):
    """Return dict set->index array. P-RUN: whole runs per word, fixed protocol seed 0."""
    if protocol == 'P-OFF':
        return {s: np.where(meta.split == s)[0] for s in ('train', 'val', 'test')}
    if protocol == 'P-RUN':
        rng = np.random.RandomState(0); sets = np.empty(len(meta), object)
        for w, g in meta.groupby('word'):
            runs = list(g.run.unique()); rng.shuffle(runs); n = len(g); cnt = {'test': 0, 'val': 0}
            for r in runs:
                idx = g.index[g.run == r]
                if cnt['test'] < 0.19 * n and len(runs) > 2: s = 'test'
                else: s = 'train'
                if s != 'train': cnt[s] += len(idx)
                sets[idx] = s
            if not (sets[g.index] == 'train').any(): sets[g.index] = 'train'
            tr = g.index[sets[g.index] == 'train']; nv = int(round(0.08 * n)) if len(tr) > 3 else 0
            if nv: sets[rng.choice(tr, nv, replace=False)] = 'val'
        return {s: np.where(sets == s)[0] for s in ('train', 'val', 'test')}
    if protocol == 'P-LOSO':
        sig = sorted(meta.signer.unique()); te = sig[fold]; va = sig[(fold + 1) % len(sig)]
        return {'test': np.where(meta.signer == te)[0], 'val': np.where(meta.signer == va)[0],
                'train': np.where(~meta.signer.isin([te, va]))[0]}
    raise ValueError(protocol)

# ---------------------------------------------------------------- features
def body_norm(X):
    xy, m = X[..., :2], X[..., 2:3]
    c = (xy[:, :, LSH] + xy[:, :, RSH]) / 2
    sw = (xy[:, :, LSH] - xy[:, :, RSH]).norm(dim=-1).median(dim=1).values.clamp(min=1e-3)[:, None, None, None]
    return (xy - c[:, :, None]) / sw * m, m, sw

def dominance_swap(X):
    """Canonical dominant hand: the hand whose wrist moves more becomes stream A (x mirrored if swapped)."""
    xy = X[..., :2]; m = X[..., 2]
    def energy(w, mm): return ((w[:, 1:] - w[:, :-1]).norm(dim=-1) * mm[:, 1:] * mm[:, :-1]).sum(1)
    eL = energy(xy[:, :, 13], m[:, :, 13]); eR = energy(xy[:, :, 34], m[:, :, 34])
    sw = eL > eR
    X = X.clone()
    if sw.any():
        Xs = X[sw]
        Xs[:, :, 13:34], Xs[:, :, 34:55] = Xs[:, :, 34:55].clone(), Xs[:, :, 13:34].clone()
        Xs[:, :, [7, 8, 9, 10, 11, 12]] = Xs[:, :, [8, 7, 10, 9, 12, 11]].clone()   # left/right body joints
        Xs[..., 0] = (1 - Xs[..., 0]) * Xs[..., 2]
        X[sw] = Xs
    return X

def srth_streams(X, norm=True, dom=True):
    if dom: X = dominance_swap(X)
    g, m, sw = body_norm(X)
    out = []
    for a, b in ((13, 34), (34, 55)):
        h, hm = X[:, :, a:b, :2], X[:, :, a:b, 2:3]
        wrist = h[:, :, :1]
        if norm:   # hand size from wrist to middle-finger MCP, median over frames with the hand present
            d = (h[:, :, 9] - h[:, :, 0]).norm(dim=-1); pres = hm[:, :, 0, 0] > 0
            s = torch.where(pres, d, torch.full_like(d, float('nan'))).nanmedian(dim=1).values
            s = torch.nan_to_num(s, nan=1.0).clamp(min=1e-3)[:, None, None, None]
            loc = (h - wrist) / s * hm
        else:
            loc = (h - wrist) / sw * hm
        out.append(torch.cat([loc.flatten(2), hm[:, :, 0]], -1))            # 43 dims
    wa, wb, nose = g[:, :, 13], g[:, :, 34], g[:, :, NOSE]
    body = torch.cat([g[:, :, :13].flatten(2), wa, wb, wb - wa, wa - nose, wb - nose], -1)   # 36 dims
    return out[0], out[1], body

def base_feats(X):
    g, m, _ = body_norm(X)
    return torch.cat([g, m], -1).flatten(2)                                # N,T,165

# ---------------------------------------------------------------- models
class BiLSTM(nn.Module):
    def __init__(s, d, c):
        super().__init__(); s.l = nn.LSTM(d, 192, 2, batch_first=True, bidirectional=True, dropout=0.2); s.f = nn.Linear(768, c)
    def forward(s, x): h, _ = s.l(x); return s.f(torch.cat([h.mean(1), h.max(1).values], -1)), None

class TransformerNet(nn.Module):
    def __init__(s, d, c, w=192):
        super().__init__(); s.i = nn.Linear(d, w); s.p = nn.Parameter(torch.zeros(1, T, w))
        s.e = nn.TransformerEncoder(nn.TransformerEncoderLayer(w, 4, 4 * w, 0.2, batch_first=True), 4); s.f = nn.Linear(w, c)
    def forward(s, x): return s.f(s.e(s.i(x) + s.p).mean(1)), None

def _adjacency():
    E = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (7, 8), (7, 9), (9, 11), (8, 10), (10, 12), (0, 7), (0, 8)]
    hand = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
    for off, wr in ((13, 11), (34, 12)):
        E += [(a + off, b + off) for a, b in hand] + [(wr, off)]
    A = np.eye(55, dtype=np.float32)
    for a, b in E: A[a, b] = A[b, a] = 1
    Dm = np.diag(1 / np.sqrt(A.sum(1))); return torch.tensor(Dm @ A @ Dm)

class GCNBlock(nn.Module):
    def __init__(s, ci, co, A, st=1):
        super().__init__(); s.A = nn.Parameter(A.clone()); s.g = nn.Conv2d(ci, co, 1)
        s.t = nn.Sequential(nn.BatchNorm2d(co), nn.ReLU(), nn.Conv2d(co, co, (9, 1), (st, 1), (4, 0)), nn.BatchNorm2d(co), nn.Dropout(0.2))
        s.r = nn.Identity() if ci == co and st == 1 else nn.Sequential(nn.Conv2d(ci, co, 1, (st, 1)), nn.BatchNorm2d(co))
    def forward(s, x): return F.relu(s.t(torch.einsum('nctv,vw->nctw', s.g(x), s.A)) + s.r(x))

class STGCN(nn.Module):
    def __init__(s, c):
        super().__init__(); A = _adjacency(); ch = [3, 64, 64, 128, 128, 256, 256]
        s.b = nn.ModuleList(GCNBlock(ch[i], ch[i + 1], A, 2 if i in (2, 4) else 1) for i in range(6)); s.f = nn.Linear(256, c)
    def forward(s, x):
        x = x.permute(0, 3, 1, 2)
        for b in s.b: x = b(x)
        return s.f(x.mean((2, 3))), None

class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, l): ctx.l = l; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.l * g, None

class SRTH(nn.Module):
    """Signer-robust two-hand network: per-stream temporal encoders, hand-to-hand cross-attention,
    temporal transformer, attention pooling, signer-adversarial head (gradient reversal)."""
    def __init__(s, c, n_sig, cross=True, adv=True, w=128):
        super().__init__(); s.cross, s.adv = cross, adv
        s.inA, s.inB, s.inC = nn.Linear(43, w), nn.Linear(43, w), nn.Linear(36, w)
        s.tc = nn.ModuleList(nn.Sequential(nn.Conv1d(w, w, 5, padding=2), nn.BatchNorm1d(w), nn.GELU(),
                                           nn.Conv1d(w, w, 5, padding=2), nn.BatchNorm1d(w), nn.GELU()) for _ in range(3))
        s.xab = nn.MultiheadAttention(w, 4, 0.1, batch_first=True); s.xba = nn.MultiheadAttention(w, 4, 0.1, batch_first=True)
        s.fuse = nn.Linear(3 * w, 2 * w); s.p = nn.Parameter(torch.zeros(1, T, 2 * w))
        s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(2 * w, 4, 4 * w, 0.2, batch_first=True), 2)
        s.att = nn.Linear(2 * w, 1); s.cls = nn.Linear(2 * w, c)
        s.sig = nn.Sequential(nn.Linear(2 * w, w), nn.ReLU(), nn.Linear(w, max(n_sig, 1)))
        s.lam = 1.0
    def forward(s, x):
        a, b, c = x
        a, b, c = [tc(lin(z).transpose(1, 2)).transpose(1, 2) for tc, lin, z in zip(s.tc, (s.inA, s.inB, s.inC), (a, b, c))]
        if s.cross:
            a = a + s.xab(a, b, b)[0]; b = b + s.xba(b, a, a)[0]
        h = s.tr(s.fuse(torch.cat([a, b, c], -1)) + s.p)
        z = (torch.softmax(s.att(h), 1) * h).sum(1)
        return s.cls(z), (s.sig(GradRev.apply(z, s.lam)) if s.adv else None)

def make(model, n_cls, n_sig):
    if model == 'bilstm': return BiLSTM(165, n_cls)
    if model == 'transformer': return TransformerNet(165, n_cls)
    if model == 'stgcn': return STGCN(n_cls)
    return SRTH(n_cls, n_sig, cross=model != 'srth_noCross', adv=model != 'srth_noAdv')

def prep(model, X):
    if model in ('bilstm', 'transformer'): return base_feats(X)
    if model == 'stgcn':
        g, m, _ = body_norm(X); return torch.cat([g, m], -1)
    return srth_streams(X, norm=model != 'srth_noNorm', dom=model != 'srth_noDom')

# ---------------------------------------------------------------- augmentation
def augment(X):
    N = len(X); xy, m = X[..., :2], X[..., 2:3]
    th = (torch.rand(N, device=X.device) - 0.5) * math.radians(20); sc = 0.9 + 0.2 * torch.rand(N, device=X.device)
    R = torch.stack([torch.cos(th), -torch.sin(th), torch.sin(th), torch.cos(th)], -1).view(N, 1, 1, 2, 2)
    c = xy[:, :, [LSH, RSH]].mean(2, keepdim=True)
    xy = ((xy - c).unsqueeze(-2) @ R).squeeze(-2) * sc[:, None, None, None] + c
    xy = xy + 0.003 * torch.randn_like(xy)
    speed = 0.8 + 0.4 * torch.rand(N)                                            # temporal resample
    idx = torch.stack([(torch.linspace(0, 1, T) * min(1.0, float(sp)) * (T - 1) + torch.rand(1) * (T - 1) * max(0.0, 1 - float(sp))).round().long().clamp(0, T - 1) for sp in speed]).to(X.device)
    xy = torch.gather(xy, 1, idx[:, :, None, None].expand(-1, -1, xy.shape[2], 2))
    m = torch.gather(m, 1, idx[:, :, None, None].expand(-1, -1, m.shape[2], 1))
    drop = torch.rand(N, 2, device=X.device) < 0.1                              # whole-hand dropout
    m = m.clone(); m[:, :, 13:34] *= (~drop[:, 0]).float()[:, None, None, None]; m[:, :, 34:55] *= (~drop[:, 1]).float()[:, None, None, None]
    return torch.cat([xy * m, m], -1)

# ---------------------------------------------------------------- train / eval
def evaluate(net, model, X, y, bs=256):
    net.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            f = prep(model, X[i:i + bs]); P.append(net(f)[0].float().cpu())
    P = torch.cat(P); top5 = (P.topk(5, 1).indices == y[:, None]).any(1).float().mean().item()
    pred = P.argmax(1).numpy(); yt = y.numpy()
    return dict(acc=float((pred == yt).mean()), top5=top5,
                macro_f1=float(f1_score(yt, pred, labels=np.unique(yt), average='macro', zero_division=0))), pred

def train_one(X, meta, protocol, fold, model, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    sp = protocol_split(meta, protocol, fold)
    Xt = torch.tensor(X, device=DEV); y = torch.tensor(meta.y.values.astype(np.int64))
    tr, va, te = sp['train'], sp['val'], sp['test']
    sig_codes = {s: i for i, s in enumerate(sorted(meta.signer.iloc[tr].unique()))}
    ys = torch.tensor([sig_codes.get(s, 0) for s in meta.signer.values])
    n_cls = int(meta.y.max()) + 1
    net = make(model, n_cls, len(sig_codes)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=HP['lr'], weight_decay=HP['wd'])
    steps = HP['epochs'] * math.ceil(len(tr) / HP['bs']); sched = torch.optim.lr_scheduler.OneCycleLR(opt, HP['lr'], total_steps=steps)
    best, best_state, bad, ep_done = -1, None, 0, 0
    t0 = time.time()
    for ep in range(HP['epochs']):
        net.train(); perm = np.random.permutation(tr)
        for i in range(0, len(perm), HP['bs']):
            b = perm[i:i + HP['bs']]
            if len(b) < 2: continue
            xb = augment(Xt[b]); f = prep(model, xb)
            if isinstance(net, SRTH): net.lam = 2 / (1 + math.exp(-10 * ep / HP['epochs'])) - 1
            logit, sl = net(f)
            loss = F.cross_entropy(logit, y[b].to(DEV), label_smoothing=HP['ls'])
            if sl is not None: loss = loss + HP['adv_w'] * F.cross_entropy(sl, ys[b].to(DEV))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        vm, _ = evaluate(net, model, Xt[va], y[va]); ep_done = ep + 1
        if vm['macro_f1'] > best: best, bad = vm['macro_f1'], 0; best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= HP['patience']: break
    net.load_state_dict(best_state)
    tm, pred = evaluate(net, model, Xt[te], y[te])
    per_signer = {str(s): float((pred[meta.signer.values[te] == s] == meta.y.values[te][meta.signer.values[te] == s]).mean())
                  for s in np.unique(meta.signer.values[te])}
    unseen = int(len(set(meta.y.values[te]) - set(meta.y.values[tr])))
    return dict(protocol=protocol, fold=fold, model=model, seed=seed, **{f'test_{k}': v for k, v in tm.items()},
                val_macro_f1=best, epochs=ep_done, params=sum(p.numel() for p in net.parameters()),
                n_train=len(tr), n_val=len(va), n_test=len(te), test_classes_unseen_in_train=unseen,
                per_signer_acc=per_signer, minutes=round((time.time() - t0) / 60, 2), hp=HP,
                test_keys=list(meta.key.values[te]), test_pred=pred.tolist())

def task_list(protocols, models=MODELS, seeds=(0, 1, 2), n_signers=None):
    out = []
    for p in protocols:
        folds = range(n_signers) if p == 'P-LOSO' else [0]
        out += [(p, f, m, s) for f in folds for m in models for s in seeds]
    return out

def run(tasks, account=0, n_accounts=1):
    OUT.mkdir(parents=True, exist_ok=True); X, meta = load_data()
    mine = [t for i, t in enumerate(tasks) if i % n_accounts == account]
    print(f'{len(mine)} tasks for account {account}; device {DEV}; {len(meta)} videos, {meta.y.max() + 1} classes')
    for p, f, m, s in mine:
        fn = OUT / f'{p}_f{f}_{m}_s{s}.json'
        if fn.exists(): continue
        r = train_one(X, meta, p, f, m, s); json.dump(r, open(fn, 'w'))
        print(f"{p} f{f} {m:13s} s{s}: acc {r['test_acc']:.4f} F1 {r['test_macro_f1']:.4f} ({r['epochs']} ep, {r['minutes']} min)")

def summary():
    rows = [json.load(open(f)) for f in OUT.glob('*.json')]
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ('test_keys', 'test_pred', 'per_signer_acc', 'hp')} for r in rows])
    g = df.groupby(['protocol', 'model'])[['test_acc', 'test_top5', 'test_macro_f1']].agg(['mean', 'std', 'count'])
    return df, g
