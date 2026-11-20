# F0. Setup for the full run (safe to re-run after a disconnect)
from google.colab import drive
drive.mount('/content/drive')
import os, pathlib, subprocess, time, json, zipfile, hashlib, shutil, re, urllib.request
import numpy as np, pandas as pd
try:
    import mediapipe, deepface  # noqa
except ImportError:
    subprocess.run('pip -q install mediapipe deepface tf-keras', shell=True, check=True)
import cv2, mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision
from deepface import DeepFace

FULL = pathlib.Path('/content/drive/MyDrive/ISL_Paper3/full')
PILOT_DIR = pathlib.Path('/content/drive/MyDrive/ISL_Paper3/pilot')
KPF = FULL / 'keypoints'; PRIVF = FULL / 'PRIVATE_do_not_share'
CUEF = PRIVF / 'cues'; CROPF = PRIVF / 'face_crops'; FLAGS = FULL / 'done_flags'
RAWF = pathlib.Path('/content/rawfull')
for p in (KPF, CUEF, CROPF, FLAGS, RAWF):
    p.mkdir(parents=True, exist_ok=True)
LOGF = FULL / 'log_videos.csv'
if not LOGF.exists():
    LOGF.write_text('key,joinkey,zip,md5,frames,fps,seconds,n_face\n')

MODELS = pathlib.Path('/content/models'); MODELS.mkdir(exist_ok=True)
for name, url in {
    'pose.task': 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task',
    'hand.task': 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task'}.items():
    if not (MODELS / name).exists():
        urllib.request.urlretrieve(url, MODELS / name)

ZIPS = {  # name: md5, from the Zenodo record 4010759
 'Adjectives_1of8.zip': 'aaa8281b31454aab89ea73ac2536d87f', 'Adjectives_2of8.zip': '3ab2ac5807fe618db236b1986f61518e',
 'Adjectives_3of8.zip': 'a39b68944aa8d0b64d794eb67c95d523', 'Adjectives_4of8.zip': '62e20ec505ff28424c57cc69b26828e4',
 'Adjectives_5of8.zip': '9388d6b0a0db9b0b8b0c44d1234a437a', 'Adjectives_6of8.zip': '5a8395d4b445dd3c98f1aab576f1be2c',
 'Adjectives_7of8.zip': '161eef14bda5b075dd821fd2dcdb300d', 'Adjectives_8of8.zip': '5b0cfd4a2e686d76f691d51fc647091f',
 'Animals_1of2.zip': '280040ce500e93df1f1794ed312f0b71', 'Animals_2of2.zip': '4e97d1f3ba6907dc38faab1ea9c7f7ac',
 'Clothes_1of2.zip': '4f7149ec93b0c2c86adea96950d23fbf', 'Clothes_2of2.zip': '5b3a2538560c21ad5e5ae0c978f4814e',
 'Colours_1of2.zip': '097cf76e442f92a66ff71cad5738b409', 'Colours_2of2.zip': '1ac3c8d153c0b77156dfcca9cc72747e',
 'Days_and_Time_1of3.zip': 'a8b4b6b9cb0dd49baa8bd1e7c7c9f14d', 'Days_and_Time_2of3.zip': '59f623e6b96513f2ff0d03f64611e5e0',
 'Days_and_Time_3of3.zip': 'c452f0e3a4a8584a1cd35782d9dc0776', 'Electronics_1of2.zip': '88307ac32a6656d7f20fb236deef7cb2',
 'Electronics_2of2.zip': '2eb262e5e543ed34c654304b78b45b49', 'Greetings_1of2.zip': '457624ce89b2d32520d6b61bd1f113a2',
 'Greetings_2of2.zip': '2dd843662545b0ca57e79cff84562698', 'Home_1of4.zip': 'af23a9589ad569a75c54782622601393',
 'Home_2of4.zip': '05bc37979fa5226506cefbef90bede69', 'Home_3of4.zip': 'c3c5a6fd6524dca5fcfd26abcb98cdcb',
 'Home_4of4.zip': '6cbd32c268c94fc7143c0b710c889187', 'Jobs_1of2.zip': '35a382630079c9d2379a39203dcff187',
 'Jobs_2of2.zip': '8793ec5786836ce89010d7367317e490', 'Means_of_Transportation_1of2.zip': '6f4ecf8589e8953b7c5b80e839ed4f44',
 'Means_of_Transportation_2of2.zip': 'ae50c82dbe19ef80ff5d4a9394ddf4db', 'People_1of5.zip': '5edbd0af6c5464c4235a09da0ebe47e9',
 'People_2of5.zip': '037c7b5cebf482b98e166a9c2848c9ee', 'People_3of5.zip': 'bf984fa782825974b3f4667a480ecdd1',
 'People_4of5.zip': 'b658bcae21a70d323e65864205551bb0', 'People_5of5.zip': 'd491f601b95f926bb5c9d3842f694a98',
 'Places_1of4.zip': 'abfc39ae673772bd944b0fd043317058', 'Places_2of4.zip': '861c2ee728a919162d8bff1e461b8699',
 'Places_3of4.zip': '69e0b24479b6c78632e75f3fa55ec380', 'Places_4of4.zip': '579a62cb9789c753d6dfa5ae6f478ae3',
 'Pronouns_1of2.zip': '854b5510d0fd07b8c85cb4dda37492b6', 'Pronouns_2of2.zip': '5fdb1cc5266be67136aca15509c978ba',
 'Seasons_1of1.zip': '56e2f91d852574c8995320d6e4d8205c', 'Society_1of3.zip': '3908f0b3fa504fe4856abb63302ddb8e',
 'Society_2of3.zip': '5b39c99ad8a20fa1369363952f776803', 'Society_3of3.zip': 'd982c072f03e581e3c90692c17a418ac',
}
BASE = 'https://zenodo.org/records/4010759/files/{}?download=1'
VID_EXT = {'.mov', '.mp4', '.avi', '.mkv', '.m4v'}
MAX_W, N_SAMPLE = 640, 7

def md5(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()

def norm(s):
    p = pathlib.Path(str(s).replace('\\', '/').lower().replace(' ', '_'))
    return f'{p.parent.name}/{p.stem}'

def new_video_models():
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(MODELS / 'pose.task')),
        running_mode=vision.RunningMode.VIDEO, num_poses=1))
    hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(MODELS / 'hand.task')),
        running_mode=vision.RunningMode.VIDEO, num_hands=2))
    return pose, hand

def head_torso_from_pose(frame, pa):
    # pa: (33,4) normalised pose landmarks of this frame; frame: full-resolution BGR
    if np.isnan(pa[0, 0]) or np.isnan(pa[11, 0]) or np.isnan(pa[12, 0]):
        return None, None
    h, w = frame.shape[:2]
    P = pa[:, :2] * np.array([w, h])
    sw = float(np.linalg.norm(P[11] - P[12]))
    if sw < 20:
        return None, None
    cx, cy = P[0]; half = 0.5 * sw
    head = frame[max(int(cy - 1.3 * half), 0):min(int(cy + 1.0 * half), h), max(int(cx - half), 0):min(int(cx + half), w)]
    tx0, tx1 = int(min(P[11, 0], P[12, 0])), int(max(P[11, 0], P[12, 0]))
    ty0 = int(min(P[11, 1], P[12, 1]) + 0.15 * sw)
    torso = frame[max(ty0, 0):min(int(ty0 + 0.7 * sw), h), max(tx0, 0):min(tx1, w)]
    return head, torso

def torso_hist(t):
    hist = cv2.calcHist([cv2.cvtColor(t, cv2.COLOR_BGR2HSV)], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    return hist / (hist.sum() + 1e-9)

def process_video(path, key):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    want = set(np.linspace(int(0.2 * n), max(int(0.8 * n) - 1, 0), N_SAMPLE).astype(int).tolist())
    pose_m, hand_m = new_video_models()
    P, H, keep = [], [], []
    i = 0
    while True:
        ok, full = cap.read()
        if not ok:
            break
        f = cv2.resize(full, (MAX_W, int(full.shape[0] * MAX_W / full.shape[1]))) if full.shape[1] > MAX_W else full
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(f[:, :, ::-1]))
        ts = int(i * 1000 / fps)
        pr = pose_m.detect_for_video(img, ts); hr = hand_m.detect_for_video(img, ts)
        pa = np.full((33, 4), np.nan, np.float32)
        if pr.pose_landmarks:
            pa[:] = [[l.x, l.y, l.z, l.visibility] for l in pr.pose_landmarks[0]]
        ha = np.full((2, 21, 3), np.nan, np.float32)
        for lms, hd in zip(hr.hand_landmarks, hr.handedness):
            ha[0 if hd[0].category_name == 'Left' else 1] = [[l.x, l.y, l.z] for l in lms]
        P.append(pa); H.append(ha)
        if i in want:
            keep.append((full, pa))
        i += 1
    cap.release(); pose_m.close(); hand_m.close()
    if i == 0:
        return None
    embs, hists, saved = [], [], False
    for full, pa in keep:
        head, torso = head_torso_from_pose(full, pa)
        if torso is not None and torso.size:
            hists.append(torso_hist(torso))
        if head is None or head.size == 0:
            continue
        try:
            reps = DeepFace.represent(img_path=head, model_name='Facenet512', detector_backend='yunet',
                                      enforce_detection=True, align=True)
        except Exception:
            continue
        best = max(reps, key=lambda r: r.get('face_confidence', 0))
        if best.get('face_confidence', 0) < 0.8:
            continue
        embs.append(np.asarray(best['embedding'], np.float32))
        if not saved:
            fa = best['facial_area']; crop = head[fa['y']:fa['y'] + fa['h'], fa['x']:fa['x'] + fa['w']]
            if crop.size:
                cv2.imwrite(str(CROPF / f'{key}.jpg'), cv2.resize(crop, (112, 112))); saved = True
    face_v = None
    if embs:
        e = np.mean(embs, 0); face_v = e / (np.linalg.norm(e) + 1e-9)
    return np.stack(P), np.stack(H), fps, face_v, (np.mean(hists, 0) if hists else None), len(embs)

# Reuse pilot outputs for the 3 pilot zips (same extraction settings), so they are not redone
pilot_log = PILOT_DIR / 'timing_videos.csv'
if pilot_log.exists():
    pl = pd.read_csv(pilot_log)
    for zname in ('Seasons_1of1.zip', 'Greetings_1of2.zip', 'Greetings_2of2.zip'):
        flag = FLAGS / f'{zname}.done'
        if flag.exists():
            continue
        prefix = zname.replace('.zip', '') + '__'
        rows = []
        for _, r in pl[pl.key.str.startswith(prefix)].iterrows():
            kp_src = PILOT_DIR / 'keypoints' / f'{r.key}.npz'; cue_src = PILOT_DIR / 'PRIVATE_do_not_share' / 'cues_v3' / f'{r.key}.npz'
            crop_src = PILOT_DIR / 'PRIVATE_do_not_share' / 'face_crops_v3' / f'{r.key}.jpg'
            if not (kp_src.exists() and cue_src.exists()):
                continue
            shutil.copy(kp_src, KPF / kp_src.name); shutil.copy(cue_src, CUEF / cue_src.name)
            if crop_src.exists():
                shutil.copy(crop_src, CROPF / crop_src.name)
            nf = int(np.load(cue_src, allow_pickle=True)['n_face'])
            rows.append(f'{r.key},{r.joinkey},{zname},{r.md5},{r.frames},{r.fps},{r.seconds},{nf}\n')
        if rows:
            with open(LOGF, 'a') as f:
                f.writelines(rows)
            flag.write_text(str(len(rows)))
            print(f'reused pilot results for {zname}: {len(rows)} videos')
todo = [z for z in ZIPS if not (FLAGS / f'{z}.done').exists()]
print(f'{len(ZIPS) - len(todo)} of {len(ZIPS)} zips done; {len(todo)} to go')

# F1. Main loop: download next zip in background, process current zip, checkpoint every video
def start_download(name):
    z = RAWF / name
    return subprocess.Popen(['wget', '-q', '-c', '-O', str(z), BASE.format(name)])

def ready_zip(name, proc):
    z = RAWF / name
    proc.wait()
    for attempt in range(2):
        if z.exists() and md5(z) == ZIPS[name]:
            return z
        print(f'{name}: md5 mismatch or missing, re-downloading (attempt {attempt + 1})')
        if z.exists():
            z.unlink()
        subprocess.run(['wget', '-q', '-O', str(z), BASE.format(name)], check=False)
    raise RuntimeError(f'{name} failed md5 twice')

todo = [z for z in ZIPS if not (FLAGS / f'{z}.done').exists()]
t_all = time.time()
proc = start_download(todo[0]) if todo else None
for zi, name in enumerate(todo):
    t_zip = time.time()
    zpath = ready_zip(name, proc)
    proc = start_download(todo[zi + 1]) if zi + 1 < len(todo) else None
    xdir = RAWF / name.replace('.zip', '')
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(xdir)
    zpath.unlink()
    vids = sorted(p for p in xdir.rglob('*') if p.suffix.lower() in VID_EXT)
    done_n = 0
    for v in vids:
        rel = pathlib.Path(name.replace('.zip', '')) / v.relative_to(xdir)
        key = '__'.join(rel.with_suffix('').parts).replace(' ', '_')
        if (KPF / f'{key}.npz').exists() and (CUEF / f'{key}.npz').exists():
            done_n += 1; continue
        t0 = time.time()
        res = process_video(v, key)
        if res is None:
            print('UNREADABLE', rel); continue
        P, H, fps, fv, th, nf = res
        np.savez_compressed(KPF / f'{key}.npz', pose=P.astype(np.float16), hands=H.astype(np.float16), fps=fps, relpath=str(rel))
        np.savez(CUEF / f'{key}.npz', face=fv if fv is not None else np.array([]), torso=th if th is not None else np.array([]),
                 n_face=nf, n_sampled=N_SAMPLE, joinkey=norm(rel))
        with open(LOGF, 'a') as f:
            f.write(f'{key},{norm(rel)},{name},{md5(v)},{len(P)},{fps:.2f},{time.time() - t0:.2f},{nf}\n')
        done_n += 1
    shutil.rmtree(xdir, ignore_errors=True)
    (FLAGS / f'{name}.done').write_text(str(done_n))
    left = len(todo) - zi - 1
    print(f'[{zi + 1}/{len(todo)}] {name}: {done_n} videos in {(time.time() - t_zip) / 60:.1f} min | '
          f'elapsed {(time.time() - t_all) / 3600:.2f} h | zips left {left}')
print('ALL ZIPS DONE' if not [z for z in ZIPS if not (FLAGS / f"{z}.done").exists()] else 'stopped early')