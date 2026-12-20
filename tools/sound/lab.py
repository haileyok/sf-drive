"""What the other sound tools share: reading and writing, pictures of spectra, loudness, faults. Nobody here can listen, so everything is measured."""
import subprocess, sys
import numpy as np
from scipy import signal
from PIL import Image, ImageDraw, ImageFont

SR = 48000


def read(path, rate=SR, mono=True):
    """samples as float64; (n,) or (n, channels)"""
    n = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels", "-of", "csv=p=0", path], capture_output=True, text=True).stdout.strip().split(",")[0])
    b = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ar", str(rate), "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(b, "<f4").reshape(-1, n).astype(float)
    return x.mean(1) if mono else x


def write(path, x, rate=SR, codec="pcm_s16le", *more):
    x = np.asarray(x, "<f4"); n = 1 if x.ndim == 1 else x.shape[1]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(rate), "-ac", str(n), "-i", "-", "-c:a", codec, *more, path], input=x.tobytes(), check=True)


def db(x): return 20 * np.log10(np.maximum(np.abs(x), 1e-9))
def rms(x): return float(np.sqrt(np.mean(np.square(x))))


# ---- loudness after ITU-R BS.1770-4 (K-weighting at 48 kHz, gated)
B1, A1 = [1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, .73248077421585]
B2, A2 = [1, -2, 1], [1, -1.99004745483398, .99007225036621]


def blocks(x, secs=.4, hop=.1):
    x = x[:, None] if x.ndim == 1 else x
    y = signal.lfilter(B2, A2, signal.lfilter(B1, A1, x, axis=0), axis=0) ** 2
    n, h = int(secs * SR), int(hop * SR); c = np.vstack([np.zeros((1, y.shape[1])), np.cumsum(y, 0)])
    if len(x) < n: return np.array([y.mean(0).sum()])
    k = np.arange(0, len(x) - n + 1, h)
    return ((c[k + n] - c[k]) / n).sum(1)


def lufs(x):
    p = blocks(x); l = -.691 + 10 * np.log10(np.maximum(p, 1e-12)); k = l > -70
    if not k.any(): return -99.
    k &= l > -.691 + 10 * np.log10(p[k].mean()) - 10
    return float(-.691 + 10 * np.log10(p[k].mean()))


def shortest(x, secs=3.): return -.691 + 10 * np.log10(np.maximum(blocks(x, secs, .25), 1e-12))


def true_peak(x): return float(db(np.abs(signal.resample_poly(x, 4, 1, axis=0)).max()))


def clicks(x, k=14.):
    """places where the wave jumps far more than it does around there: (second, how many times)"""
    x = x if x.ndim == 1 else x.mean(1)
    d = np.abs(np.diff(x, 2)); m = np.sqrt(np.maximum(signal.fftconvolve(d ** 2, np.ones(1201) / 1201, "same"), 0)) + 1e-5; r = d / m
    p, _ = signal.find_peaks(r, height=k, distance=480)
    return [(round(float(i) / SR, 3), round(float(r[i]), 1)) for i in p]


def seam(x):
    """a loop's join against the rest of it: jump of the wave and of its slope, in units of what is usual inside"""
    d = np.abs(np.diff(x)); e = np.abs(np.diff(x, 2)); return round(float(abs(x[0] - x[-1]) / (np.percentile(d, 99) + 1e-9)), 2), round(float(abs((x[1] - x[0]) - (x[0] - x[-1])) / (np.percentile(e, 99) + 1e-9)), 2)


# ---- pictures
def font(n=13):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",):
        try: return ImageFont.truetype(f, n)
        except OSError: pass
    return ImageFont.load_default()


def heat(v):
    v = np.clip(v, 0, 1); p = np.array([0, .25, .5, .75, 1.]); c = np.array([[0, 0, 8], [60, 15, 110], [185, 55, 90], [250, 145, 40], [255, 250, 200]], float)
    return np.stack([np.interp(v, p, c[:, k]) for k in range(3)], -1).astype(np.uint8)


def picture(x, title="", hi=16000, lo=30, w=1100, h=340, log=True, span=75, win=4096, marks=()):
    """spectrogram with the wave above it"""
    x = x if x.ndim == 1 else x.mean(1); n = len(x); hop = max(1, n // w); pad = np.pad(x, win // 2, mode="constant")
    f = np.fft.rfftfreq(win, 1 / SR); g = np.hanning(win); S = np.empty((w, len(f)))
    for i in range(w): S[i] = np.abs(np.fft.rfft(pad[min(i * hop, n - 1):][:win] * g if len(pad[min(i * hop, n - 1):]) >= win else np.r_[pad[min(i * hop, n - 1):], np.zeros(win)][:win] * g))
    S = db(S / (win / 4)); y = np.geomspace(max(lo, 20), hi, h) if log else np.linspace(lo, hi, h)
    a = np.stack([np.interp(y, f, s) for s in S], 1)[::-1]; top = np.percentile(a, 99.7)
    im = Image.fromarray(heat((a - top + span) / span)); W = 60; out = Image.new("RGB", (w + W, h + 110), (12, 12, 14)); out.paste(im, (W, 84)); d = ImageDraw.Draw(out); F = font(12)
    m = np.abs(x).max() + 1e-9
    for i in range(w):
        s = x[i * hop:(i + 1) * hop]
        if len(s): d.line([(W + i, 52 - 28 * s.max() / m), (W + i, 52 - 28 * s.min() / m)], fill=(130, 190, 220))
    d.text((6, 4), f"{title}   {n / SR:.2f} s   peak {db(m):.1f} dB   rms {db(rms(x)):.1f} dB   {lufs(x):.1f} LUFS", fill=(235, 235, 235), font=F)
    for q in ([50, 100, 200, 500, 1000, 2000, 5000, 10000] if log else np.linspace(lo, hi, 7)):
        if lo <= q <= hi:
            v = 84 + h - 1 - (np.log(q / max(lo, 20)) / np.log(hi / max(lo, 20)) if log else (q - lo) / (hi - lo)) * h; d.line([(W - 5, v), (W, v)], fill=(200, 200, 200)); d.text((4, v - 7), f"{q:.0f}", fill=(200, 200, 200), font=F)
    for t in np.linspace(0, n / SR, 11): d.text((W + t * SR / n * w - 8, 84 + h + 6), f"{t:.2f}", fill=(170, 170, 170), font=F)
    for t, s in marks: X = W + t * SR / n * w; d.line([(X, 84), (X, 84 + h)], fill=(120, 255, 170)); d.text((X + 3, 86), s, fill=(120, 255, 170), font=F)
    return out


def sheet(pics, path, cols=1):
    w = max(p.width for p in pics); h = max(p.height for p in pics); r = -(-len(pics) // cols); o = Image.new("RGB", (w * cols, h * r), (12, 12, 14))
    for i, p in enumerate(pics): o.paste(p, (w * (i % cols), h * (i // cols)))
    o.save(path); return path
