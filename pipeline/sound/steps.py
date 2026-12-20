"""Her steps: low trainers on concrete, asphalt, grass, soil and wood, dry and wet, walking and running, each more than a dozen times, cut out of recordings in the
public domain (steps.py lists them).   steps.py <raw folder> <out folder> [name ...]

A strip holds all variants of one kind behind one another; the page plays a piece of it. In every piece the foot touches the ground `LEAD` seconds after its start."""
import json, os, sys
import numpy as np
from scipy import signal
from coupe import burst
from engine import fir, noise
from lab import *

RAW, OUT = sys.argv[1] + "/", sys.argv[2] + "/"; os.makedirs(OUT, exist_ok=True)
LEAD, GAP = .012, .03


def hp(x, lo, hi=0): x = signal.sosfiltfilt(signal.butter(3, lo, "high", fs=SR, output="sos"), x); return signal.sosfiltfilt(signal.butter(2, hi, "low", fs=SR, output="sos"), x) if hi else x


def quieten(x, over=1.6, floor=.06, win=1024):
    """takes out what is always there: in each band the level of its quietest fifth of the time"""
    f, t, Z = signal.stft(x, SR, nperseg=win, noverlap=win * 3 // 4); P = np.abs(Z) ** 2; q = np.percentile(signal.convolve2d(P, np.ones((1, 9)) / 9, "same", "symm"), 18, axis=1)[:, None] * 1.6
    g = np.sqrt(np.maximum(1 - over * q / (P + 1e-20), floor ** 2)); g = signal.convolve2d(g, np.ones((3, 3)) / 9, "same", "symm"); return signal.istft(Z * g, SR, nperseg=win, noverlap=win * 3 // 4)[1][:len(x)]


def events(x, apart, band=(150, 6000), over=2.2):
    """moments when a foot touches the ground: the level rises far above what it was just before"""
    y = signal.sosfiltfilt(signal.butter(2, band, "band", fs=SR, output="sos"), x) ** 2; e = np.sqrt(signal.fftconvolve(y, np.r_[np.zeros(240), np.ones(240)] / 240, "same") + 1e-12); s = np.sqrt(signal.fftconvolve(y, np.ones(4800) / 4800, "same") + 1e-12)
    med = np.median(e); r = np.log(e + med * .5); d = r - np.roll(r, 480); d[:480] = 0; p, _ = signal.find_peaks(d * (e > med * over), height=.9, distance=int(apart * SR)); out = []
    for i in p:
        a = max(0, i - 900); w = y[a:i + 900]; k = np.argmax(np.sqrt(np.convolve(w, np.ones(48) / 48, "same")) > .22 * np.sqrt(np.convolve(w, np.ones(48) / 48, "same")).max()); out.append(a + int(k))
    return out


def pieces(name, apart, secs, want, lo=70, clean=True, frm=0, to=1e9, skip=(), over=2.2):
    """the `want` steps of a recording that are most like each other in level and colour, cut and cleaned"""
    x = read(RAW + name + "/sound.wav" if os.path.exists(RAW + name + "/sound.wav") else RAW + name)[int(frm * SR):]; x = x[:int(min(to - frm, 1e6) * SR)]; x = hp(x, lo); y = quieten(x) if clean else x; at = events(y, apart, over=over); n = int(secs * SR); L = int(LEAD * SR); cut = []
    for k, i in enumerate(at):
        if i < L or i + n > len(y) or k in skip: continue
        w = y[i - L:i + n].copy(); w[:L] *= np.linspace(0, 1, L) ** 2; e = int(n * .35); w[-e:] *= np.cos(np.linspace(0, np.pi / 2, e)) ** 2; cut.append(w)
    f = np.fft.rfftfreq(n + L, 1 / SR); B = np.array([[db(rms(np.fft.irfft(np.fft.rfft(w) * ((f > a) & (f < b))))) for a, b in ((70, 250), (250, 800), (800, 2500), (2500, 9000))] for w in cut]); m = np.median(B, 0); far = np.abs(B - m).max(1); o = np.argsort(far)[:want]; o.sort()
    print(f"  {name}: {len(at)} steps, {len(o)} taken, off the usual by {far[o].max():.0f} dB at most"); return [cut[i] for i in o]


def same_level(P, to=-26., keep=.35):
    """brings the pieces together in level, but not wholly: `keep` of their differences stays"""
    l = np.array([float(-.691 + 10 * np.log10(blocks(np.r_[p, np.zeros(SR // 2)], .2, .02).max())) for p in P]); m = np.median(l); to = m if to is None else to; return [p * 10 ** ((to - v + (v - m) * keep) / 20) for p, v in zip(P, l)]


def shaped(P, freqs, gains): return [np.fft.irfft(np.fft.rfft(p, 2 * len(p)) * fir(freqs, gains, np.fft.rfftfreq(2 * len(p), 1 / SR)))[:len(p)] for p in P]


def soften(P, k=.4):
    """rubber gives: the point of the first contact is rounder than a hard floor's"""
    out = []
    for p in P: q = np.abs(p).max() * k; y = np.tanh(signal.resample_poly(p, 2, 1) / q) * q; out.append(signal.resample_poly(y, 1, 2)[:len(p)])
    return out


def add(a, b, at, gain):
    i = int(at * SR); n = max(len(a), i + len(b)); y = np.zeros(n); y[:len(a)] += a; y[i:i + len(b)] += b * gain; return y


def strip(name, P, k=.4):
    P = same_level(soften(P, k), None); P = [np.r_[p, np.zeros(int(GAP * SR))] for p in P]; at = np.cumsum([0] + [len(p) for p in P]); x = np.concatenate(P); q = np.abs(x).max(); x *= min(1, .89 / q)
    np.save(OUT + name + ".npy", x.astype(np.float32)); json.dump({"cuts": [[round(at[i] / SR, 4), round((len(P[i]) - GAP * SR) / SR, 4)] for i in range(len(P))]}, open(OUT + name + ".json", "w")); print(f"{name:14s}{len(P)} steps {len(x) / SR:.1f} s  peak {db(np.abs(x).max()):.1f}", flush=True)


def walk_of(P, soles, rng, slap, late=(.085, .13)):
    """a walking step: heel first, weaker and rounder than a runner's foot, then the ball, then a breath of a scuff as it rolls off"""
    out = []; heel = shaped(P, [60, 200, 900, 2500, 7000, 16000], [2, 0, -3, -8, -15, -26]); ball = shaped(P, [60, 200, 900, 2500, 7000, 16000], [-7, -3, -4, -8, -13, -24])
    for i in range(len(P)):
        j = (i * 5 + 3) % len(P); y = add(heel[i], ball[j], rng.uniform(*late), slap * rng.uniform(.6, 1.15)); s = soles[int(rng.integers(len(soles)))]; out.append(add(y, s, rng.uniform(.10, .17), rng.uniform(.4, 1.) * rms(P[i]) / rms(s) * .22))
    return out


def do_concrete():
    rng = np.random.default_rng(1); run = pieces("fsd_170501", .25, .24, 12) + pieces("fsd_170505", .25, .24, 6); run = same_level(run); dust = pieces("fsd_431893", .3, .22, 8, lo=500)
    out = shaped(run, [50, 120, 300, 900, 2000, 5000, 12000], [3, 2, 0, -2, -1, -3, -7])      # outside there is no room to ring in
    out = [add(p, dust[i % len(dust)], .02, rms(p) / rms(dust[i % len(dust)]) * .25) for i, p in enumerate(out)]; strip("concrete_run", same_level(out)); strip("concrete_walk", same_level(walk_of(run[:16], dust, rng, .55)))


def do_asphalt():
    """rougher and duller than slabs: the light shoes on paving, with grit"""
    rng = np.random.default_rng(2); run = same_level(pieces("fsd_273115", .3, .24, 9) + pieces("fsd_273113", .3, .24, 7)); dust = pieces("fsd_431893", .3, .22, 8, lo=700)
    out = shaped(run, [50, 120, 300, 700, 1500, 4000, 12000], [0, 1, -2, 0, 2, 3, 0]); out = [add(p, dust[(i * 3) % len(dust)], .012, rms(p) / rms(dust[(i * 3) % len(dust)]) * .42) for i, p in enumerate(out)]; strip("asphalt_run", same_level(out)); strip("asphalt_walk", same_level(walk_of(run, dust, rng, .5)))


def do_grass():
    run = same_level(pieces("fsd_426315", .25, .30, 16, lo=60)); strip("grass_run", run); w = pieces("fsd_426315", .25, .34, 20, lo=60)[::-1]; leaf = pieces("fsd_429802", .5, .42, 8, lo=120); rng = np.random.default_rng(3); out = []
    for i in range(14): p = shaped([w[i]], [60, 200, 900, 3000, 9000], [-3, -4, -2, 0, -1])[0]; q = leaf[i % len(leaf)]; out.append(add(q / rms(q), p / rms(p), rng.uniform(.0, .10), .55))
    strip("grass_walk", same_level(out))


def do_soil():
    run = same_level(pieces("fsd_278925", .3, .26, 8, lo=60) + pieces("fsd_319225", .3, .26, 8, lo=60)); strip("soil_run", run); w = shaped(pieces("fsd_353799", .5, .36, 6, lo=60, clean=False), [60, 200, 900, 2500, 9000], [2, 2, 0, -7, -13]) + pieces("fsd_319224", .3, .34, 9, lo=60); strip("soil_walk", same_level(shaped(w, [60, 200, 900, 3000, 9000], [0, 0, 0, -2, -5])))


def do_wood():
    run = same_level(pieces("fsd_273407", .3, .30, 7) + pieces("fsd_273406", .3, .30, 7)); strip("wood_run", run); rng = np.random.default_rng(4); dust = pieces("fsd_431893", .3, .22, 8, lo=700); strip("wood_walk", same_level(walk_of(run, dust, rng, .6)))


def do_wet():
    """only the water: laid over any of the others when the ground is wet"""
    a = pieces("fsd_48248", .35, .22, 7, lo=900); b = pieces("fsd_404472", .3, .24, 6, lo=1100); c = pieces("fsd_249930", .2, .24, 5, lo=900); strip("wet", same_level(shaped(a + b + c, [500, 1500, 4000, 9000, 16000], [-8, 0, 0, -3, -9])))


def do_cloth():
    """jeans and an open jacket: soft rubs, one for each stride"""
    x = hp(read(RAW + "fsd_13849/sound.wav"), 350, 9000); y = hp(read(RAW + "fsd_381656/sound.wav"), 350, 9000); out = []; rng = np.random.default_rng(5)
    for src, spots in ((x, (.05, .42, .60, 1.52, 1.72, 1.95)), (y, (3.1, 3.7, 8.9, 13.1, 15.6, 18.8, 19.4, 20.5))):
        for a in spots:
            n = int(rng.uniform(.26, .36) * SR); w = src[int(a * SR):][:n]; e = np.sqrt(signal.fftconvolve(w ** 2, np.ones(2400) / 2400, "same")) + 1e-6; out.append(w / e ** .6 * np.hanning(n) ** .8)
    strip("cloth", same_level(out, -30, .2))


def do_others():
    """the others' shoes where they aren't soft: leather soles and boots, on the same tiles as above. They go into the pack that comes last; until then everybody wears trainers"""
    rng = np.random.default_rng(6); dust = pieces("fsd_431893", .3, .22, 8, lo=700)

    def hard(P, eq, toe, late, tick):
        P = shaped(same_level(P), *eq); flat = shaped(P, [60, 300, 1200, 4000, 12000], [-3, -1, -4, -10, -16]); out = []
        for i, p in enumerate(P):
            t = np.arange(int(.05 * SR)) / SR; q = burst(len(t), rng, [900, 1800, 4500, 11000], [-14, 0, -4, -20], .0003, .0022); h = p.copy(); h[int(LEAD * SR):][:len(q)] += q / np.abs(q).max() * np.abs(p).max() * tick * rng.uniform(.6, 1.2)
            y = add(h, flat[(i * 5 + 3) % len(P)], rng.uniform(*late), toe * rng.uniform(.6, 1.2)); s = dust[int(rng.integers(len(dust)))]; out.append(add(y, s, rng.uniform(.1, .16), rng.uniform(.3, .9) * rms(p) / rms(s) * .12))
        return same_level(out)
    strip("hard_walk", hard(pieces("fsd_273109", .25, .22, 8) + pieces("fsd_273116", .25, .22, 6), ([60, 150, 400, 900, 2000, 4000, 9000], [-6, -6, -3, 3, 8, 9, 5]), .5, (.075, .115), .16), .6)


for name in sys.argv[3:] or ["concrete", "asphalt", "grass", "soil", "wood", "wet", "cloth"]: globals()["do_" + name]()
