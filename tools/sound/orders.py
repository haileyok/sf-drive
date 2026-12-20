"""How loud each engine order is: follows the revs through a recording, turns time into crank angle, reads the spectrum there.
   orders.py <file> <from s> <to s> <third order low Hz> <high Hz>"""
import sys
import numpy as np
from scipy import signal
from lab import *


def track(x, lo, hi, hop=.02, win=8192, jump=.035):
    """frequency of the third order (firing of a six) at each hop: the comb of orders 1.5, 3, 4.5, 6, 9 that stands out most, moving slowly"""
    f = np.fft.rfftfreq(win * 2, 1 / SR); n = int(len(x) / SR / hop); c = np.geomspace(lo, hi, 240); g = np.hanning(win); p = np.pad(x, win // 2); S = np.empty((n, 240))
    for i in range(n):
        a = np.abs(np.fft.rfft(p[int(i * hop * SR):][:win] * g, win * 2)); a = np.log(a + 1e-7); a -= signal.medfilt(a, 61); a = np.maximum(a, 0)
        S[i] = sum(w * np.interp(c * k, f, a) for k, w in ((.5, .8), (1, 1.6), (1.5, .8), (2, 1.2), (3, .8), (4, .5), (1.25, -.5), (.75, -.5)))
    step = np.log(c[1] / c[0]); reach = max(1, int(jump / step)); B = np.empty((n, 240), int); s = S[0]
    for i in range(1, n):
        m = np.stack([np.roll(s, k) - 1e9 * ((np.arange(240) - k < 0) | (np.arange(240) - k > 239)) - .15 * abs(k) for k in range(-reach, reach + 1)]); b = m.argmax(0); B[i] = np.arange(240) - (b - reach); s = m.max(0) + S[i]
    j = int(s.argmax()); path = [j]
    for i in range(n - 1, 0, -1): j = int(np.clip(B[i][j], 0, 239)); path.append(j)
    return np.arange(n) * hop, signal.savgol_filter(c[path[::-1]], 7, 2)


def turned(x, t, f3, per=512):
    """the recording over crank angle: `per` samples a cycle (two turns)"""
    cyc = np.cumsum(np.interp(np.arange(len(x)) / SR, t, f3 / 6)) / SR; k = np.arange(int(cyc[-1] * per)) / per; at = np.interp(k, cyc, np.arange(len(x)))
    return np.interp(at, np.arange(len(x)), x)


def levels(x, t, f3, top=24, cycles=32):
    per = 1024; y = turned(x, t, f3, per); n = per * cycles; w = signal.windows.blackmanharris(n); P = [np.abs(np.fft.rfft(y[i:i + n] * w)) ** 2 for i in range(0, len(y) - n, n // 4)] or [np.abs(np.fft.rfft(y[:n] * w[:len(y)], n)) ** 2]
    p = np.mean(P, 0); half = [p[int(h * cycles) - 3:int(h * cycles) + 4].sum() for h in range(1, top * 2 + 1)]; floor = [np.median(p[int((h - .4) * cycles):int((h - .15) * cycles)]) * 7 for h in range(1, top * 2 + 1)]
    return 10 * np.log10(half), 10 * np.log10(floor)


if __name__ == "__main__":
    x = read(sys.argv[1]); a, b, lo, hi = map(float, sys.argv[2:6]); x = x[int(a * SR):int(b * SR)]; t, f = track(x, lo, hi)
    print("revs", " ".join(f"{v * 20:.0f}" for v in f[::max(1, len(f) // 16)])); L, N = levels(x, t, f); m = L.max()
    print("order  level  over noise"); print("  ".join(f"{(h + 1) / 2:g}:{L[h] - m:.0f}/{L[h] - N[h]:.0f}" for h in range(len(L))))
