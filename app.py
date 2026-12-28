import os, csv, zipfile, urllib.request
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import gradio as gr

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'fan_type_data')
ZIP  = os.path.join(BASE, 'fan_type_dataset.zip')
URL  = 'https://zenodo.org/api/records/24090898/files/TinyOL-ARLDA_fan_dataset_v1.zip.zip/content'
UA   = {'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36'}

SR, N_FFT, HOP, N_MELS = 8000, 512, 160, 40
AR = {'none': 'سليمة', 'imbalance': 'عدم اتزان', 'friction': 'انحلال'}


def mel_filterbank(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=20.0):
    def hz2mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel2hz(m): return 700.0 * (10 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz2mel(fmin), hz2mel(sr / 2), n_mels + 2)
    bins = np.floor((n_fft + 1) * mel2hz(mels) / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        l, c, r = bins[i], bins[i + 1], bins[i + 2]
        if r <= l:
            r = l + 1
        for k in range(l, c):
            if c > l:
                fb[i, k] = (k - l) / (c - l)
        for k in range(c, r):
            if r > c:
                fb[i, k] = (r - k) / (r - c)
    return fb


FB = mel_filterbank()


def load_audio(path, sr=SR):
    fs, x = wavfile.read(path)
    x = np.asarray(x)
    if x.dtype.kind in 'iu':
        x = x / float(np.iinfo(x.dtype).max)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if fs != sr:
        g = np.gcd(int(sr), int(fs))
        x = resample_poly(x, int(sr) // g, int(fs) // g).astype(np.float32)
    return x


def fingerprint(path):
    x = load_audio(path)
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    n = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    frames = x[idx] * np.hanning(N_FFT).astype(np.float32)
    P = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    M = 10 * np.log10(P @ FB.T + 1e-10)
    return np.concatenate([M.mean(axis=0), M.std(axis=0)])


def prepare():
    if not os.path.exists(os.path.join(DATA, 'labels.csv')):
        if not os.path.exists(ZIP) or os.path.getsize(ZIP) < 10_000_000:
            req = urllib.request.Request(URL, headers=UA)
            with urllib.request.urlopen(req, timeout=300) as r, open(ZIP, 'wb') as f:
                f.write(r.read())
        with zipfile.ZipFile(ZIP) as z:
            z.extractall(DATA)

    lbl_dir = None
    for dirpath, _, filenames in os.walk(DATA):
        if 'labels.csv' in filenames:
            lbl_dir = dirpath
            break
    rows = list(csv.DictReader(open(os.path.join(lbl_dir, 'labels.csv'))))
    rows.sort(key=lambda r: (r['fault_type'], r['file']))

    root = None
    for dirpath, _, filenames in os.walk(DATA):
        if os.path.exists(os.path.join(dirpath, rows[0]['file'])):
            root = dirpath
            break

    X = np.stack([fingerprint(os.path.join(root, r['file'])) for r in rows])
    y = np.array([r['fault_type'] for r in rows])

    train_mask = np.zeros(len(y), bool)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        train_mask[idx[:int(round(len(idx) * 0.7))]] = True

    mu = X[train_mask].mean(axis=0)
    sd = X[train_mask].std(axis=0) + 1e-8
    Z = (X - mu) / sd
    classes = np.unique(y)
    cent = np.stack([Z[train_mask][y[train_mask] == c].mean(axis=0) for c in classes])
    dist_all = np.sqrt(((Z[:, None, :] - cent[None, :, :]) ** 2).sum(axis=-1))
    own = np.array([dist_all[i, list(classes).index(y[i])] for i in range(len(y))])
    thr = float(np.quantile(own[train_mask], 0.99))
    np.savez(MODEL, mu=mu, sd=sd, classes=classes, cent=cent, thr=thr)
    return mu, sd, classes, cent, thr


MODEL = os.path.join(BASE, 'model.npz')

if os.path.exists(MODEL):
    _d = np.load(MODEL)
    MU, SD = _d['mu'], _d['sd']
    CLASSES, CENT, THR = _d['classes'], _d['cent'], float(_d['thr'])
else:
    MU, SD, CLASSES, CENT, THR = prepare()


def distances(v):
    return np.sqrt(((v[:, None, :] - CENT[None, :, :]) ** 2).sum(axis=-1))


def predict(path):
    if not path:
        return 'ارفعي تسجيل الأول', ''
    try:
        v = ((fingerprint(path) - MU) / SD)[None, :]
    except Exception:
        return 'مش قادر أقرا الملف ده، جرّبي ملف wav', ''
    dv = distances(v)[0]
    k = int(dv.argmin())
    verdict = 'مش واضح' if dv[k] > THR else AR[CLASSES[k]]
    line = '   |   '.join(f'{AR[c]}: {dv[i]:.1f}' for i, c in enumerate(CLASSES))
    return verdict, line


CSS = """
.gradio-container {max-width: 920px !important; margin: auto !important;}
#head h1 {font-size: 30px; margin-bottom: 2px;}
#head h3 {font-size: 17px; font-weight: 400; opacity: .8; margin-top: 0;}
"""

with gr.Blocks(theme=gr.themes.Soft(primary_hue='teal'), css=CSS, title='MachinEar') as demo:
    gr.Markdown(
        '# MachinEar\n'
        '### نوع العطل من صوت المروحة\n'
        'ارفعي تسجيل للمروحة، والنموذج يقول نوع العطل لو الصوت قريب من واحد من التلات حالات اللي اتعلمها. '
        'ولو الصوت غريب عليه، بيقول «مش واضح» بدل ما يخمّن.',
        elem_id='head',
    )
    with gr.Row():
        with gr.Column(scale=3):
            audio = gr.Audio(type='filepath', label='ارفعي تسجيل صوت المروحة (wav)')
            btn = gr.Button('حلّلي الصوت', variant='primary')
        with gr.Column(scale=2):
            out = gr.Textbox(label='النتيجة', lines=1)
            dist = gr.Textbox(label='المسافات', lines=1)
    gr.Markdown('*الموديل اتعلم على مروحة واحدة، وتلات حالات: سليمة، عدم اتزان، احتكاك.*')
    btn.click(predict, inputs=audio, outputs=[out, dist])
    audio.change(predict, inputs=audio, outputs=[out, dist])

demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
