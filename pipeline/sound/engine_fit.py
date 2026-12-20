"""Sets the engine model against recordings of real flat-sixes: third-octave spectra give FIT (one curve for all revs), orders and noise are printed beside theirs.
   engine_fit.py <raw folder> [--write]      the recordings are only measured here; what of them may be shipped is another question (see CREDITS.md)"""
import glob, json, sys
import numpy as np
import engine
from lab import *
from orders import track, levels

RAW = sys.argv[1] + "/"
REF = [  # name, file, from, to, third order lo hi, load, weight for the curve
    ("idle", "fsd_113216", 4, 14, 45, 70, .22, .7), ("free rev 2.6k", "fsd_90404", 4.9, 6., 90, 160, .6, .5), ("1972 4.7k", "ia_SSE*in_fast*", 5.9, 7.6, 180, 300, 1, .6), ("racing 7k", "ref/File_*RS_ogg", 1.2, 3.4, 250, 420, 1, 1.2),
    ("1967 5k", "ref/File_*1967*", 5.7, 8.7, 160, 330, 1, .8), ("2006 5k", "ref/File_2006*", 3.5, 6.8, 170, 330, 1, .8), ("2006 3.9k", "ref/File_2006*", 25, 32, 170, 230, .7, .8)]
C = 1000 * 2. ** (np.arange(-14, 14) / 3)


def third(x):
    f, p = signal.welch(x / rms(x), SR, nperseg=16384); return np.array([10 * np.log10(p[(f >= q * 2 ** (-1 / 6)) & (f < q * 2 ** (1 / 6))].sum() * f[1] + 1e-12) for q in C])


def brief(L, N):
    m = L.max(); pick = [1.5, 2, 3, 4, 4.5, 5, 6, 7.5, 9, 10.5, 12, 15, 18, 21, 24]; return " ".join(f"{o:g}:{L[int(o * 2) - 1] - m:.0f}/{L[int(o * 2) - 1] - N[int(o * 2) - 1]:.0f}" for o in pick)


diff, wts = [], []
for name, path, a, b, lo, hi, load, w in REF:
    x = read(glob.glob(RAW + path + "/sound.*")[0])[int(a * SR):int(b * SR)]; t, f3 = track(x, lo, hi); r = float(np.median(f3) * 20)
    y, fc = engine.exhaust(r, load, max(8, int(r / 120 * 3))); T = third(x); Y = third(y); ok = (C > np.median(f3) * .8) & (T > T.max() - 55)
    diff.append(np.where(ok, T - Y, np.nan)); wts.append(np.where(ok, w, 0))
    tt = np.arange(0, 3 * len(y) / SR, .02); yy = np.tile(y, 3)
    print(f"{name:14s}{r:6.0f}/min  crest {db(np.abs(x).max()) - db(rms(x)):.0f} / {db(np.abs(y).max()) - db(rms(y)):.0f}\n   real  {brief(*levels(x, t, f3))}\n   ours  {brief(*levels(yy, tt, np.full(len(tt), fc * 6)))}")
    print("   third-octaves, real - ours:", " ".join("  ." if not k else f"{v:3.0f}" for v, k in zip(T - Y, ok)))
D, W = np.array(diff), np.array(wts); m = np.nansum(np.where(W > 0, D, 0) * W, 0) / np.maximum(W.sum(0), 1e-9)
m = np.convolve(np.pad(m, 1, mode="edge"), [.25, .5, .25], "valid"); m -= np.average(m, weights=W.sum(0))
old = np.interp(np.log(C), np.log(engine.FIT_EX[0]), engine.FIT_EX[1])
if "--write" in sys.argv: json.dump([[round(float(q), 1) for q in C], [round(float(v), 1) for v in m + old]], open(engine.CURVE, "w"))
