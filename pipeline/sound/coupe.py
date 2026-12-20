"""Everything the coupe says, as WAVs with their loop points.   coupe.py <raw folder> <out folder> [part ...]

Engine: the idle, the start and the switching off are one real flat-six (public domain); every loop above that comes from engine.py, tinted by what the recordings of
real ones showed at those revs. All loops hold whole cycles and begin at the same crank angle. Tyres, wind, body: shaped noise and ringing modes; squeal: a real skid."""
import json, os, sys
import numpy as np
from scipy import signal
import engine
from engine import fir, noise, modes, exhaust, bay
from lab import *
from orders import track

RAW, OUT = sys.argv[1] + "/", sys.argv[2] + "/"; os.makedirs(OUT, exist_ok=True)
PART = sys.argv[3:]
C = 1000 * 2. ** (np.arange(-14, 14) / 3)
# third octaves, real - model, after engine_fit.py: idle, free revving, the mean of three roads, a racing one
REST = {1170: [0, -2, -1, -3, -3, 3, -3, -10, -10, -10, -10, 4, 4, 2, 2, 4, 4, 2, 1, 3, 3, 5, 6, 8, 9, 9, 8, 4], 2477: [0, 0, 0, 0, 1, -3, -3, 1, 4, -8, -9, -9, -7, -2, 3, 1, -2, -4, -6, -5, -4, -3, -2, -1, 1, 4, 4, 2],
        4600: [0, 0, 0, 0, 0, 0, 0, 4, -4, 4, 1, 1, -2, -2, -2, -4, -2, 0, -1, -1, -1, -1, -1, 0, 0, 0, -1, -2], 7050: [0] * 28}


def tint(rpm, f):
    k = sorted(REST); t = np.log(k); v = [np.interp(np.log(rpm), t, [REST[q][i] for q in k]) for i in range(28)]; v = np.convolve(np.pad(v, 1, mode="edge"), [.25, .5, .25], "valid")
    return fir(C, v, f)


def save(name, x, **more):
    np.save(OUT + name + ".npy", x.astype(np.float32)); json.dump(more, open(OUT + name + ".json", "w")); print(f"{name:12s}{len(x) / SR:6.2f} s  {'stereo' if x.ndim > 1 else 'mono  '}  {heard(x):6.1f} LUFS  peak {db(np.abs(x).max()):5.1f}  {more}", flush=True)


def heard(x): y = np.concatenate([x, x]) if len(x) < SR else x; return lufs(y if y.ndim > 1 else np.stack([y, y], 1))      # one channel comes out of both speakers


def loud(x, to): return x * 10 ** ((to - heard(x)) / 20)


def circle(x, H):
    return np.fft.irfft(np.fft.rfft(x, axis=0) * (H if x.ndim == 1 else H[:, None]), len(x), axis=0)


def smear(f, ms, seed):
    """a silencer's chambers, the road and the car's tail send each tone on its own way: some milliseconds that differ from tone to tone (level stays, the pulses' points go)"""
    g = np.random.default_rng(seed).uniform(0, 1, 500); at = np.r_[np.arange(0, 2000, 45), np.geomspace(2000, 24000, 60)]; tau = np.interp(f, at, g[:len(at)]) * ms / 1000 * np.clip(f / 160, .25, 1)
    return np.exp(-2j * np.pi * np.cumsum(tau) * f[1])


def mean_cycle(x, cycles, per=1024):
    x = x if x.ndim == 1 else x.mean(1); n = len(x); k = np.arange(cycles * per) / per * (n / cycles); y = np.interp(k, np.arange(n + 1), np.r_[x, x[0]]).reshape(cycles, per).mean(0); return y / rms(y)


def step_with(x, cycles, like):
    """turns a loop so that its mean cycle lies on another's; returns it and how alike they are"""
    a = np.fft.rfft(mean_cycle(x, cycles)); b = np.fft.rfft(like); r = np.fft.irfft(b * np.conj(a)) / len(like); s = int(r.argmax()); return np.roll(x, int(round(s / len(like) * len(x) / cycles)), axis=0), float(r.max())


def join(x, n, fade):
    """a loop of n samples out of a longer piece: its end is faded into what stood before its start"""
    y = x[fade:fade + n].copy(); w = np.sin(np.linspace(0, np.pi / 2, fade)) ** 2; w = w if x.ndim == 1 else w[:, None]; y[-fade:] = y[-fade:] * np.sqrt(1 - w) + x[:fade] * np.sqrt(w); return y


def wide_of(x, much, rng):
    """a second channel for a recording that has one: the same sound with other phases above 250 Hz"""
    f = np.fft.rfftfreq(len(x), 1 / SR); g = np.cumsum(rng.standard_normal(len(f) // 400 + 2)); ph = np.interp(np.arange(len(f)), np.arange(len(g)) * 400, g * 1.6)
    s = np.fft.irfft(np.fft.rfft(x) * np.exp(1j * ph) * (f > 0) / (1 + (250 / np.maximum(f, 1)) ** 2), len(x)) * much; return np.stack([x + s, x - s], 1)


def press(y, k=3.): r = k * rms(y); return np.tanh(y / r) * r


def shaped(y, rpm):
    f = np.fft.rfftfreq(len(y), 1 / SR); return press(circle(y, tint(rpm, f) * smear(f, 9., 51)))


def even(x, lo, hi, cps, crossed):
    """a recording with its revs made even: whole cycles, joined in step"""
    t, f3 = track(x, lo, hi); f3 = signal.savgol_filter(f3, 31, 2); cyc = np.concatenate([[0], np.cumsum(np.interp(np.arange(len(x) - 1) / SR, t, f3 / 6))]) / SR
    up = signal.resample_poly(x, 4, 1); n = int(cyc[-1] / cps * SR); at = np.interp(np.arange(n) / SR * cps, cyc, np.arange(len(x))); return np.interp(at * 4, np.arange(len(up)), up)


def do_engine():
    rng = np.random.default_rng(3); x = read(RAW + "fsd_113216/sound.wav"); x = x[int(3.5 * SR):int(16 * SR)]; rpm = 1170; cps = rpm / 120; y = even(x, 45, 70, cps, 2); T = SR / cps
    # ---- the piece of 26 cycles whose end is most like its beginning
    k, fade = 26, int(2 * T); best = (-9, 0)
    for a in range(fade, len(y) - int((k + 1) * T) - fade, int(T / 6)):
        p, q = y[a - fade:a + fade], y[a - fade + int(round(k * T)):][:2 * fade]; best = max(best, (float(np.dot(p, q) / np.linalg.norm(p) / np.linalg.norm(q)), a))
    a = best[1]; n = int(round(k * T)); idle = join(y[a - fade:a + n], n, fade); print("idle: start and end alike", round(best[0], 2))
    f = np.fft.rfftfreq(n, 1 / SR); idle = circle(idle, np.clip((f - 18) / 14, 0, 1)); idle = wide_of(idle, .34, rng); like = mean_cycle(idle, k); save("ex_idle", loud(idle, -23), fc=k / (n / SR), rpm=rpm)
    on = (1500, 2100, 2900, 3900, 5100, 6300, 7400); off = (1700, 2600, 3800, 5400, 7200); chain = {}
    for r in on:
        c = int(round(2.3 * r / 120)); y, fc = exhaust(r, .95 if r > 2500 else .6 + .35 * (r - 1500) / 1000, c, 11, wide=.42); y = shaped(y, r); y, q = step_with(y, c, like); like = mean_cycle(y, c); chain[r] = like
        print("  like the one before", round(q, 2), end="  "); save(f"ex_on_{r}", loud(y, -23), fc=fc, rpm=r)
    for r in off:
        c = int(round(2.3 * r / 120)); y, fc = exhaust(r, .04, c, 23, wide=.5); y = shaped(y, r); y, q = step_with(y, c, chain[min(chain, key=lambda v: abs(np.log(v / r)))])
        print("  like the one on load", round(q, 2), end="  "); save(f"ex_off_{r}", loud(y, -23), fc=fc, rpm=r)
    like = None; ways = lambda n: smear(np.fft.rfftfreq(n, 1 / SR), 7., 52)
    for r, l in ((1000, .3), (2300, 1), (3700, 1), (5400, 1), (7200, 1), (2400, 0), (4400, 0), (7000, 0)):
        c = int(round(2. * r / 120)); y, fc = bay(r, l, c); y = press(circle(y, ways(len(y)))); y, q = step_with(y, c, like) if like is not None else (y, 1); like = mean_cycle(y, c); save(f"bay_{'on' if l else 'off'}_{r}", loud(y, -23), fc=fc, rpm=r)


def do_start():
    """starter, catch and settling (its own idle begins to fade at 3 s: from 2 s on the loop takes over); the switching off, with the last turns and the drip of the pipes"""
    x = read(RAW + "fsd_113215/sound.wav"); g = 10 ** ((-23 - heard(x[int(2. * SR):int(3. * SR)])) / 20); y = x[:int(3.05 * SR)].copy(); e = int(1.0 * SR); y[-e:] *= np.cos(np.linspace(0, np.pi / 2, e)); y[:240] *= np.linspace(0, 1, 240); save("start", y * g, over=2.05, fade=1.)
    x = read(RAW + "fsd_113217/sound.wav"); g = 10 ** ((-23 - heard(x[int(.8 * SR):int(1.75 * SR)])) / 20); y = x[int(1.70 * SR):int(3.55 * SR)].copy(); b, e = int(.06 * SR), int(.6 * SR); y[:b] *= np.sin(np.linspace(0, np.pi / 2, b)); y[-e:] *= np.linspace(1, 0, e) ** 2; save("stop", y * g)


def ring(n, rng, lo, hi, m, t60, tilt=0.):
    """m ringing modes between lo and hi Hz; t60 at 200 Hz, shorter the higher"""
    t = np.arange(n) / SR; y = np.zeros(n)
    for q in np.exp(rng.uniform(np.log(lo), np.log(hi), m)): y += np.sin(2 * np.pi * q * t + rng.uniform(0, 6.28)) * np.exp(-t * 6.9 / (t60 * (200 / max(q, 60)) ** .6 * rng.uniform(.6, 1.5))) * rng.uniform(.3, 1) * (q / lo) ** tilt
    return y / np.abs(y).max()


def burst(n, rng, freqs, gains, attack, decay):
    t = np.arange(n) / SR; f = np.fft.rfftfreq(n, 1 / SR); y = noise(n, f, rng, freqs, gains); return y * (1 - np.exp(-t / attack)) * np.exp(-t / decay)


def tail(y, ms=8): k = int(ms * SR / 1000); y = y.copy(); y[-k:] *= np.linspace(1, 0, k); return y


def do_pops():
    """what is left of the fuel burns in the pipe: a steep blow that the silencer answers, darker or sharper by chance; and the cut of a gear change under load"""
    for i in range(6):
        rng = np.random.default_rng(70 + i); n = int(.34 * SR); t = np.arange(n) / SR; f = np.fft.rfftfreq(n, 1 / SR); y = np.zeros(n); at = 0.
        for b in range((1, 2, 1, 3, 1, 2)[i]):
            u = np.maximum(t - at, 0); y += rng.uniform(.6, 1.1) * (u > 0) * (np.exp(-u / .0011) * 1.5 - .9 * np.exp(-u / .0045)) * (1 - np.exp(-(u / .00012))); at += rng.uniform(.014, .038)
        e = np.convolve(np.abs(y), np.exp(-np.arange(1500) / 420), "full")[:n]; y = y / np.abs(y).max() + noise(n, f, rng, [80, 300, 900, 2500, 7000, 16000], [-16, -4, 0, -3, -12, -26]) * e / e.max() * .34
        H = modes(f, [(92, 1.6, 7), (188, 2.4, 6), (322, 3, 7), (505, 4, 5), (770, 4, 6), (1130, 5, 4), (1720, 5, 4)]) * fir([30, 80, 300, 1200, 3500, 9000, 18000], [-14, -2, 2, 0, -5 - i % 3 * 2, -16, -30], f)
        y = np.fft.irfft(np.fft.rfft(y) * H, n); y = tail(y * np.exp(-t / .085)); save(f"pop_{i}", y / np.abs(y).max() * .8)
    for i in range(3):
        rng = np.random.default_rng(90 + i); n = int(.30 * SR); t = np.arange(n) / SR; f = np.fft.rfftfreq(n, 1 / SR)
        y = burst(n, rng, [50, 120, 400, 1500, 5000, 15000], [-6, 0, -1, -5, -14, -28], .0012, .028) * .8 + ring(n, rng, 55, 420, 9, .16, -.4) * .9 + burst(n, rng, [900, 2500, 7000, 16000], [-12, 0, -4, -16], .0004, .005) * .22
        save(f"cut_{i}", tail(y) / np.abs(y).max() * .7)
    for i in range(2):                                                    # a claw ring goes home in the gearbox
        rng = np.random.default_rng(120 + i); n = int(.13 * SR); y = ring(n, rng, 260, 2600, 16, .035) + burst(n, rng, [300, 1500, 6000, 15000], [-6, 0, -8, -24], .0005, .007) * .5; save(f"claw_{i}", tail(y) / np.abs(y).max() * .6)


def do_gears():
    """teeth of the last drive at 20 m/s: 286 a second, those of the gear in use some 2.6 times as many; uneven as real wheels are. Played faster and slower with the road."""
    n = int(3.6 * SR); t = np.arange(n) / SR; rng = np.random.default_rng(8); f = np.fft.rfftfreq(n, 1 / SR); y = np.zeros(n); turn = round(9.2 * 3.6) / 3.6; pin = round(9.2 * 3.44 * 3.6) / 3.6
    for teeth, base, a in ((31, turn, 1.), (62, turn, .5), (93, turn, .2), (24, pin, .55), (48, pin, .22)):
        for s, b in ((0, 1.), (-1, .22), (1, .25), (-2, .09), (2, .1)): y += a * b * np.sin(2 * np.pi * (teeth + s) * base * t + rng.uniform(0, 6.28))
    y *= 1 + .14 * noise(n, f, rng, [.3, 2, 6, 20], [0, 0, -8, -60]); y = y / rms(y) + noise(n, f, rng, [80, 300, 900, 2500, 8000], [-12, 0, -3, -14, -34]) * .25; save("gears", loud(y, -26), v=20)


def rough(n, f, rng, much, lo=.3, hi=9.):
    """slow unevenness of a road or of the wind, around 1"""
    return np.exp(noise(n, f, rng, [lo * .5, lo, hi, hi * 2.5], [-14, 0, -9, -60]) * much)


def two(make):
    """two channels, alike in the deep and apart above"""
    a, b, c = make(0), make(1), make(2); n = len(a); f = np.fft.rfftfreq(n, 1 / SR); same = 1 / (1 + (f / 500) ** 2); A, B, D = map(np.fft.rfft, (a, b, c)); return np.stack([np.fft.irfft(D * np.sqrt(same) + q * np.sqrt(1 - same), n) for q in (A, B)], 1)


def grains(n, rng, per_s, make, spread=.9):
    y = np.zeros(n + SR // 4); w = int(per_s * n / SR)
    for a in rng.integers(0, n, w): g = make(rng) * np.exp(rng.standard_normal() * spread); y[a:a + len(g)] += g
    y[:SR // 4] += y[n:]; return y[:n]


def do_tyres():
    """rolling noise as measured beside roads: a hump at 800 to 1000 Hz, falling 9 dB an octave above and below; wet: hiss of the water torn off, from 2 kHz up; soil and grass: deep, with stalks and grit"""
    n = int(4.2 * SR); f = np.fft.rfftfreq(n, 1 / SR)
    def asphalt(k):
        rng = np.random.default_rng(200 + k); y = noise(n, f, rng, [30, 80, 200, 420, 800, 1100, 1700, 3000, 6000, 12000, 20000], [-13, -8, -8, -5, 0, 0, -6, -14, -24, -36, -50]); return y * rough(n, f, rng, .11)
    save("roll", loud(two(asphalt), -24), v=18)
    def drop(rng): L = int(rng.uniform(.0015, .009) * SR); t = np.arange(L) / L; return np.sin(2 * np.pi * rng.uniform(1800, 7500) * np.arange(L) / SR * (1 + .4 * t)) * np.exp(-t * 5) * (1 - np.exp(-t * 20))
    def wet(k):
        rng = np.random.default_rng(210 + k); y = noise(n, f, rng, [80, 300, 900, 2000, 4500, 8000, 13000, 20000], [-26, -17, -8, -1, 0, -3, -10, -22]) * rough(n, f, rng, .16) + grains(n, rng, 900, drop) * .5; return y / rms(y)
    save("roll_wet", loud(two(wet), -24), v=14)
    def grit(rng): L = int(rng.uniform(.001, .006) * SR); return rng.standard_normal(L) * np.exp(-np.arange(L) / L * 5)
    def soft(k):
        rng = np.random.default_rng(220 + k); y = noise(n, f, rng, [25, 60, 140, 350, 900, 3000, 9000], [-6, 0, -3, -10, -18, -25, -38]) * rough(n, f, rng, .30, .8, 14); g = grains(n, rng, 420, grit, 1.1); g = np.fft.irfft(np.fft.rfft(g) * fir([100, 600, 2500, 7000, 16000], [-20, -4, 0, -5, -20], f), n); return y + g / rms(g) * .30 * rough(n, f, rng, .3, .8, 14)
    save("roll_soft", loud(two(soft), -24), v=8)
    n2 = int(5.4 * SR); f2 = np.fft.rfftfreq(n2, 1 / SR)
    def air(k):
        rng = np.random.default_rng(230 + k); y = noise(n2, f2, rng, [20, 60, 150, 400, 1000, 2500, 6000, 14000], [-8, 0, -1, -6, -13, -22, -34, -52]) * rough(n2, f2, rng, .26, .25, 5); h = noise(n2, f2, rng, [300, 900, 2200, 6000, 14000], [-20, -4, 0, -6, -22]) * rough(n2, f2, rng, .45, .3, 6); return y + h * .16
    save("air", loud(two(air), -24), v=30)


def do_body():
    """wheels over a kerb or a hole: the tyre slaps, the strut's rubber takes it, the body answers at 45 to 90 Hz, small things inside follow"""
    for i in range(5):
        rng = np.random.default_rng(300 + i); n = int(.42 * SR); t = np.arange(n) / SR
        y = ring(n, rng, 42, 95, 4, .10) * 1.0 + ring(n, rng, 110, 340, 8, .07) * .55 + burst(n, rng, [60, 160, 500, 1300, 4000, 12000], [-6, 0, -3, -9, -22, -40], .003, .020) * .5
        late = int(rng.uniform(.012, .030) * SR); y[late:] += (ring(n, rng, 500, 2400, 12, .03) * .10 + ring(n, rng, 60, 180, 4, .10) * .35)[:n - late]; save(f"thump_{i}", tail(y, 30) / np.abs(y).max() * .75)


def raw(name, a, b, lo=0., hi=24000., rate=1.):
    """a piece of a recording between two seconds, without what lies below lo and above hi"""
    x = read(RAW + name + "/sound.wav")[int(a * SR):int(b * SR)]
    if lo: x = signal.sosfiltfilt(signal.butter(3, lo, "high", fs=SR, output="sos"), x)
    if hi < 20000: x = signal.sosfiltfilt(signal.butter(3, hi, "low", fs=SR, output="sos"), x)
    return x


def ends(x, a_ms, b_ms):
    a, b = int(a_ms * SR / 1000), int(b_ms * SR / 1000); x = x.copy(); x[:a] *= np.sin(np.linspace(0, np.pi / 2, a)) ** 2; x[-b:] *= np.cos(np.linspace(0, np.pi / 2, b)) ** 2; return x


def even_level(x, secs=.35):
    e = np.sqrt(signal.fftconvolve(x ** 2, np.hanning(int(secs * SR)) / np.hanning(int(secs * SR)).sum(), "same") + 1e-9); return x / e * np.median(e)


SSE = "ia_SSE_Library_VEHICLES_VEH"


def do_skids():
    """real skids, their level evened out, joined to loops; what film took of their heights is given back as faint hiss"""
    for name, piece, secs, lo in (("squeal_deep", (SSE + "Skid_Choice_heavy_car_skids_medium_distance_CS_USC", 24.2, 28.0), 3.1, 420), ("squeal_high", (SSE + "Skid_Big_optical_car_skids_CS_USC", 18.3, 21.25), 2.3, 420), ("slide_soft", (SSE + "Skid_Car_skid_on_dirt_no_engine_CS_USC", 2.95, 5.3), 1.8, 90)):
        x = even_level(raw(*piece, lo)); n, fade = int(secs * SR), int(.45 * SR); y = join(x[len(x) - n - fade:], n, fade); f = np.fft.rfftfreq(n, 1 / SR); rng = np.random.default_rng(len(name))
        e = np.sqrt(np.maximum(circle(y ** 2, 1 / (1 + (f / 60) ** 2)), 0)); y = y / rms(y) + noise(n, f, rng, [3000, 5500, 8000, 12000, 18000], [-40, -8, 0, -4, -16]) * e / rms(e) * .035; save(name, loud(wide_of(y, .3, rng), -23))


def do_knocks():
    for name, piece, end in (("crash_hard", (SSE + "Car_CRASH_Heavy_short_car_crash_CS_USC", .30, 2.5, 35), 500), ("crash_metal", (SSE + "Car_CRASH_Car_in_and_run_into_metal_fence_CS_USC", 11.02, 12.2, 50), 500), ("crash_sheet_0", (SSE + "Car_CRASH_Car_crashes_into_metal_sign_CS_USC", 6.28, 6.95, 60), 200), ("crash_sheet_1", (SSE + "Car_CRASH_Car_crashes_into_metal_sign_CS_USC", 6.90, 7.75, 60), 250)):
        x = ends(raw(*piece), 1.5, end); save(name, x / np.abs(x).max() * .8)
    for i in range(3):                                                    # bumper and sheet pushed in a little: a thud, plastic that gives way, a rattle after it
        rng = np.random.default_rng(400 + i); n = int(.5 * SR); y = ring(n, rng, 60, 190, 6, .10) + ring(n, rng, 240, 1500, 18, .05) * .55 + burst(n, rng, [100, 400, 1200, 3500, 9000], [-8, 0, -2, -9, -24], .0015, .018) * .7
        for _ in range(9): a = int(rng.exponential(.05) * SR) + 300; g = burst(int(.03 * SR), rng, [600, 1800, 5000, 12000], [-8, 0, -3, -18], .0004, .004) * rng.uniform(.05, .28); y[a:a + len(g)] += g[:max(0, n - a)]
        save(f"knock_{i}", tail(y, 40) / np.abs(y).max() * .7)


def do_doors():
    x = ends(raw("fsd_387983", .38, 1.12, 40), 4, 120); save("door_open", x / np.abs(x).max() * .5)
    x = ends(raw("fsd_208695", .10, .56, 30), 3, 150); save("door_shut", x / np.abs(x).max() * .7)
    x = ends(raw("fsd_200974", .26, 1.05, 120), 4, 60); save("handbrake", x / np.abs(x).max() * .35)


if __name__ == "__main__":
    for part in PART or ["engine", "start", "pops", "gears", "tyres", "body", "skids", "knocks", "doors"]: globals()["do_" + part]()
