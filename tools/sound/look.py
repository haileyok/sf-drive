"""Measures rendered plays and draws them.   look.py <out.png> <file.wav> ..."""
import os, sys
from lab import *
P = []
for p in sys.argv[2:]:
    x = read(p, mono=False); s = shortest(x); q = [round(float(v), 0) for v in s[::8]]
    print(f"{os.path.basename(p):14s} {lufs(x):6.1f} LUFS  short-term {s.max():.1f} at most, true peak {true_peak(x):.1f} dB, crest {db(np.abs(x).max()) - db(rms(x)):.0f}, clicks {[c for c in clicks(x) if c[1] > 20][:8]}\n    every 2 s: {' '.join(f'{v:.0f}' for v in q)}")
    P.append(picture(x, os.path.basename(p), w=1500, h=300, win=2048))
sheet(P, sys.argv[1], 1)
