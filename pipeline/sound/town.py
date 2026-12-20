"""The city around her: beds that lie under everything, sounds that come now and then, what the walls send back.   town.py <raw folder> <out folder> [part ...]

Beds from recordings made in San Francisco (public domain) where there is one that is calm for long enough; wind, leaves, water, hum, siren, ticks and the music behind
the doors of bars are made here. Two folders come out of it: <out>/town (needed at once) and <out>/events (comes after everything else)."""
import json, os, sys
import numpy as np
from scipy import signal
import coupe
from coupe import *

HOME = sys.argv[2] + "/"


def to(folder): os.makedirs(HOME + folder, exist_ok=True); coupe.OUT = HOME + folder + "/"


def stereo(name, a=0., b=1e9):
    p = RAW + name; p += "/" + next(f for f in sorted(os.listdir(p)) if f.startswith("sound.")); x = read(p, mono=False)[int(a * SR):int(min(b, 1e6) * SR)]; return x if x.shape[1] == 2 else np.repeat(x, 2, 1)


def cut(x, lo=0., hi=24000., order=3):
    if lo: x = signal.sosfiltfilt(signal.butter(order, lo, "high", fs=SR, output="sos"), x, axis=0)
    if hi < 20000: x = signal.sosfiltfilt(signal.butter(order, hi, "low", fs=SR, output="sos"), x, axis=0)
    return x


def calm(x, secs, edges=(60, 200, 600, 1800, 5000, 12000), busy=None):
    """where a recording has `secs` seconds in which nothing sticks out in any part of the spectrum (busy: except in this one, the more the better); returns the second"""
    m = x.mean(1); f, t, Z = signal.stft(m, SR, nperseg=4096, noverlap=2048); P = np.abs(Z) ** 2; B = np.array([10 * np.log10(P[(f >= a) & (f < b)].mean(0) + 1e-14) for a, b in zip(edges[:-1], edges[1:])]); B = signal.convolve2d(B, np.ones((1, 5)) / 5, "same", "symm"); w = int(secs / (t[1] - t[0])); best = None
    for i in range(0, B.shape[1] - w, 6):
        b = B[:, i:i + w]; s = np.percentile(b, 99, 1) - np.median(b, 1) + .5 * (np.median(b, 1) - np.percentile(b, 2, 1))
        if busy is not None: s[busy] *= -.4
        s = s.sum()
        if best is None or s < best[0]: best = (s, t[i])
    print(f"    calm for {secs:.0f} s from {best[1]:.1f} s ({best[0]:.1f} dB in all)"); return best[1]


def bed(name, x, secs, fade=2., level=-26., eq=None, soft=0., **more):
    """a loop of `secs` out of x, whose slow ups and downs are evened by `soft`"""
    n, F = int(secs * SR), int(fade * SR); y = x[:n + F].copy(); assert len(y) == n + F, (name, len(y) / SR)
    if soft: e = np.sqrt(signal.fftconvolve((y ** 2).mean(1), np.hanning(SR * 2) / SR, "same") + 1e-12); y *= ((np.median(e) / e) ** soft)[:, None]
    y = join(y, n, F)
    if eq: y = circle(y, fir(*eq, np.fft.rfftfreq(n, 1 / SR)))
    save(name, loud(y, level), **more)


def smooth_out(x, k=1.5, secs=2.5):
    """nothing in a bed may be recognised when it comes round again: in each third of an octave what rises more than k times above its surroundings in time is held down"""
    out = np.empty_like(x)
    for c in range(x.shape[1]):
        f, t, Z = signal.stft(x[:, c], SR, nperseg=2048, noverlap=1536); w = int(secs / (t[1] - t[0])) | 1
        for lo in 60 * 2 ** (np.arange(0, 26) / 3):
            b = (f >= lo) & (f < lo * 2 ** (1 / 3))
            if b.any(): e = np.sqrt((np.abs(Z[b]) ** 2).mean(0)) + 1e-9; e = np.convolve(np.pad(e, 2, mode="edge"), np.ones(5) / 5, "valid"); m = signal.medfilt(np.pad(e, w, mode="reflect"), w)[w:-w]; Z[b] *= np.minimum(1, k * m / e)
        y = signal.istft(Z, SR, nperseg=2048, noverlap=1536)[1]; out[:, c] = y[:len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))
    return out


def do_city():
    """streets between offices by day: engines, tyres and fans far and near"""
    x = cut(stereo("ia_aporee_20379_23701_FinDis"), 38); a = 25 + calm(x[25 * SR:290 * SR], 30); bed("bed_city", smooth_out(x[int(a * SR):][:30 * SR]), 27, 2.5, eq=([30, 60, 120, 250, 500, 1000, 2500, 6000, 14000], [-20, -12, -7, -3, 0, 1, 1, 0, -4]), soft=.4)


def do_far():
    """the freeway and thousands of streets from a hill: no single car any more"""
    x = cut(stereo("ia_aporee_71000_82805_1711200635highwaycamionspompiersBernalHeightsPark"), 35); a = calm(x[:200 * SR], 21, (60, 200, 600, 1800)); bed("bed_far", smooth_out(x[int(a * SR):][:21 * SR]), 18, 2.5, eq=([30, 60, 120, 250, 500, 900, 1600, 3000, 8000], [-18, -9, -4, -1, 0, -1, -4, -12, -30]), soft=.5, rate=40)


def clear(x, over=1.5, floor=.05, share=22):
    """takes out what hisses all the time: in each band the level of its quietest fifth"""
    f, t, Z = signal.stft(x, SR, nperseg=2048, noverlap=1536); P = np.abs(Z) ** 2; q = np.percentile(signal.convolve2d(P, np.ones((1, 7)) / 7, "same", "symm"), share, axis=1)[:, None] * 1.5; g = np.sqrt(np.maximum(1 - over * q / (P + 1e-22), floor ** 2)); g = signal.convolve2d(g, np.ones((3, 5)) / 15, "same", "symm"); return signal.istft(Z * g, SR, nperseg=2048, noverlap=1536)[1][:len(x)]


def do_birds():
    """a park at the edge of the city in the morning, only the birds of it"""
    x = stereo("ia_aporee_13252_15487_NS120408ElPolinSpringdawn", 24, 117); x = cut(x, 1500, order=5); a = calm(x, 27, (1500, 2200, 3200, 4500, 6500, 10000)); y = x[int(a * SR):][:int(29 * SR)]
    bed("bed_birds", np.stack([clear(y[:, c]) for c in (0, 1)], 1), 26, 2., -30)


def gusts(n, f, rng, much, lo=.06, hi=.7): return np.exp(noise(n, f, rng, [lo * .4, lo, hi, hi * 3, hi * 12], [-10, 0, -8, -60, -160]) * much)


def do_wind():
    """a bare hilltop: the air breaks at one's ears (deep), and hisses over grass and edges when it blows harder"""
    n = int(15 * SR); f = np.fft.rfftfreq(n, 1 / SR); slow = gusts(n, f, np.random.default_rng(610), .30)
    def make(k):
        rng = np.random.default_rng(600 + k); own = slow * gusts(n, f, rng, .18, .3, 3.); deep = noise(n, f, rng, [20, 45, 90, 180, 400, 900, 2500, 8000], [-10, -2, 0, -4, -11, -20, -36, -60]) * own * rough(n, f, rng, .22, .8, 12); over = noise(n, f, rng, [150, 400, 900, 2200, 5000, 12000], [-16, -4, 0, -3, -11, -30]); return deep + .34 * over * own ** 2.2
    save("bed_wind", loud(two(make), -26), rate=44)


def do_leaves():
    """crowns of trees in the wind: the spectrum of two recordings of it (a hump at 0.7 to 1.5 kHz, thousands of leaves up to 6 kHz), each twig in its own time"""
    n = int(13 * SR); f = np.fft.rfftfreq(n, 1 / SR); slow = gusts(n, f, np.random.default_rng(630), .32, .10, .8)
    def leaf(rng): L = int(rng.uniform(.001, .007) * SR); return rng.standard_normal(L) * np.exp(-np.arange(L) / L * 5)
    def make(k):
        rng = np.random.default_rng(620 + k); y = 0
        for lo, mid, hi, g in ((250, 700, 1500, 1.), (700, 1600, 3200, .8), (1800, 3800, 8000, .5)): y = y + g * noise(n, f, rng, [lo, mid, hi], [-18, 0, -18]) * slow ** (1 + .5 * (mid > 1000)) * gusts(n, f, rng, .30, .4, 5.)
        q = press(grains(n, rng, 420, leaf, .6), 4.); q = np.fft.irfft(np.fft.rfft(q) * fir([300, 1200, 3500, 8000, 16000], [-20, -3, 0, -6, -22], f), n); return y + q / rms(q) * .5 * slow ** 2
    save("bed_leaves", loud(two(make), -28), rate=56)


def do_bay():
    """small waves against a quay"""
    n = int(15 * SR); f = np.fft.rfftfreq(n, 1 / SR); t = np.arange(n) / SR
    def make(k):
        rng = np.random.default_rng(640 + k); y = noise(n, f, rng, [40, 120, 400, 1500, 5000, 12000], [-6, 0, -5, -12, -22, -40]) * gusts(n, f, rng, .35, .1, .6) * .13
        for a in np.array([.3, 1.1, 3.4, 5.9, 6.5, 8.8, 11.3, 12.0, 13.9]) + rng.uniform(-.25, .25, 9):
            L = int(rng.uniform(1.0, 2.2) * SR); u = np.arange(L) / L; w = noise(L, np.fft.rfftfreq(L, 1 / SR), rng, [80, 260, 700, 2000, 6000, 12000], [-16, -3, 0, -5, -13, -28]) * np.minimum(u / .16, 1) ** 2 * np.exp(-3.4 * u) * (1 - u) * rng.uniform(.4, 1.5); np.add.at(y, (int(a * SR) + np.arange(L)) % n, w)
        for _ in range(26): L = int(rng.uniform(.02, .07) * SR); u = np.arange(L) / SR; q = rng.uniform(260, 900); np.add.at(y, (int(rng.uniform(0, n)) + np.arange(L)) % n, np.sin(2 * np.pi * q * (u + 3.5 * u * u)) * np.sin(np.pi * np.arange(L) / L) ** 2 * rng.uniform(.05, .35))
        return y
    save("bed_bay", loud(two(make), -28), rate=44)


def do_hum():
    """trolley wires: mains and its overtones, faintly beating, and the rare crackle of a damp insulator"""
    n = int(4 * SR); f = np.fft.rfftfreq(n, 1 / SR); t = np.arange(n) / SR; rng = np.random.default_rng(650); y = np.zeros(n)
    for q, g in ((120, 0), (240, -7), (360, -4), (480, -14), (600, -11), (720, -17), (1080, -19), (1800, -27)):
        for d in (-.25, 0, .25): y += 10 ** (g / 20) * np.sin(2 * np.pi * (q + d) * t + rng.uniform(0, 6.28)) * (1 if d == 0 else .3)
    y /= rms(y); y += noise(n, f, rng, [300, 1500, 4000, 9000], [-20, -4, 0, -10]) * .05 * rough(n, f, rng, .8, 2, 30); save("loop_hum", loud(y, -30), rate=28)
    # the cable that runs under its slot all day: a deep whirr, the strands over the pulleys, a loose lid
    n = int(5 * SR); f = np.fft.rfftfreq(n, 1 / SR); t = np.arange(n) / SR; beat = 1 + .45 * np.sin(2 * np.pi * 9.4 * t) + .2 * np.sin(2 * np.pi * 18.8 * t + 1)
    y = noise(n, f, rng, [40, 90, 160, 300, 700, 2000, 6000], [-10, 0, -3, -8, -14, -24, -40]) * (1 + .15 * (beat - 1)) + noise(n, f, rng, [500, 1200, 1900, 3200, 7000], [-24, -4, 0, -8, -26]) * .28 * beat * rough(n, f, rng, .35, .5, 6)
    for q, g in ((94, -6), (188, -10), (282, -16)): y += 10 ** (g / 20) * np.sin(2 * np.pi * q * t + .8 * np.sin(2 * np.pi * .4 * t))
    for a in np.arange(0, 5, 1 / 4.7)[:-1] + rng.uniform(-.004, .004, 23): L = int(.05 * SR); np.add.at(y, (int(a * SR) + np.arange(L)) % n, ring(L, rng, 700, 3200, 7, .05) * rng.uniform(.3, 1.) * tail(np.ones(L), 10))
    save("loop_cable", loud(y, -28), rate=40)


def do_mast():
    """Sutro Tower: 298 m of steel in the wind off the ocean. Each strut and each guy sings its own note as the wind passes it (the air lets go of it at 0.2 times speed by width: 5 to 40 cm
    in 6 to 14 m/s give 60 to 600 Hz; the deepest left out, small speakers have nothing of them), all of them rising and falling together with the gusts; under it the transmitters' house with its transformers and fans"""
    n = int(12 * SR); f = np.fft.rfftfreq(n, 1 / SR); t = np.arange(n) / SR; rng = np.random.default_rng(660); blow = gusts(n, f, rng, .26, .09, .4); y = noise(n, f, rng, [40, 90, 220, 500, 1200, 3000, 8000, 14000], [-20, -8, 0, -4, -13, -26, -46, -64]) * blow * .7
    for k in range(15):
        q = 96 * (640 / 96) ** ((k + rng.uniform(-.3, .3)) / 14); wide = q * rng.uniform(.012, .03); own = blow * gusts(n, f, rng, .34, .12, .6); bend = np.cumsum(np.log(own) - np.log(own).mean()); bend -= np.linspace(0, bend[-1], n)
        a = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * np.exp(-.5 * ((f - 40) / wide) ** 2), n); b = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * np.exp(-.5 * ((f - 40) / wide) ** 2), n)
        w = signal.hilbert(a) * np.exp(2j * np.pi * (np.round((q - 40) * 12) / 12 * t + .035 * q * bend / SR)); v = w.real; y += v / rms(v) * own ** 1.25 * (q / 200) ** -.15 * rng.uniform(.15, .55)
    save("loop_mast", loud(press(y, 6.), -28), rate=40)
    n = int(4 * SR); f = np.fft.rfftfreq(n, 1 / SR); t = np.arange(n) / SR; y = noise(n, f, rng, [50, 110, 240, 600, 1600, 5000], [-14, -4, 0, -4, -14, -34]) * rough(n, f, rng, .12, .5, 6) * .55
    for q, g in ((120, 0), (240, -3), (360, -11), (480, -9), (600, -18), (720, -20), (87.5, -8), (175, -12)):
        for d in (-.25, 0, .25): y += 10 ** (g / 20) * .7 * np.sin(2 * np.pi * (q + d) * t + rng.uniform(0, 6.28)) * (1 if d == 0 else .22)
    save("loop_station", loud(y, -28), rate=32)


def do_tunnel():
    """the mouth of a tunnel: what goes on in a tube of nine metres comes out as one long, hollow sound, with the tube's own notes in it"""
    n = int(9 * SR); f = np.fft.rfftfreq(n, 1 / SR); rng = np.random.default_rng(670); w = np.fft.rfft(rng.standard_normal(n)) * 10 ** (np.interp(np.log(np.maximum(f, 1)), np.log([25, 50, 110, 260, 700, 1800, 5000]), [-22, -5, 0, -4, -11, -22, -44]) / 20); H = np.full(len(f), .5)
    for m in range(1, 24): q = 343 / 2 / 7.5 * np.sqrt(m ** 2 + .35 * (m % 3)); H += 1.5 * np.exp(-.5 * ((f - q) / (1.2 + .02 * q)) ** 2) * m ** -.15
    y = np.fft.irfft(w * H, n); y = y / rms(y) * gusts(n, f, rng, .28, .12, .8)
    # wheels far in: a swell now and then, darker
    for at, long, g in ((1.2, 4.2, .9), (5.6, 3.0, .6)): u = (np.arange(n) / SR - at) % 9 / long; y += noise(n, f, rng, [40, 90, 200, 480, 1200], [-12, 0, -2, -12, -34]) * np.where(u < 1, np.sin(np.pi * np.clip(u, 0, 1)) ** 2, 0) * g
    save("loop_tunnel", loud(press(y, 4.), -28), rate=36)


def do_ticks():
    """the posts at crossings: a quick rattle at 880 Hz while one may walk, one soft knock a second while one waits"""
    t = np.arange(int(.045 * SR)) / SR; hit = sum(g * np.sin(2 * np.pi * q * t) * np.exp(-t / d) for q, g, d in ((880, 1., .008), (1760, .45, .005), (2640, .28, .0035), (3520, .12, .002), (430, .3, .006))) * np.minimum(t / .0004, 1); hit = tail(hit, 8)
    y = np.zeros(SR)
    for i in range(8): y[i * SR // 8:][:len(hit)] += hit
    save("loop_walk", np.roll(y / np.abs(y).max() * .5, 400), rate=48); save("tick", np.r_[np.zeros(96), hit / np.abs(hit).max() * .4], rate=48)


def do_walls():
    """what comes back from walls: mirror images between two rows of houses, each time a little more scattered, then a tail; the first sound itself isn't in it. Energy 1 for each ear."""
    def street(width, up, secs, t60, seed, scatter, tail_db, keep, first=0.):
        rng = np.random.default_rng(seed); n = int(secs * SR); f = np.fft.rfftfreq(n, 1 / SR); y = np.zeros((n, 2)); near = width * .28; dist = []
        for k in range(1, 40):                                              # she stands nearer to one side
            for side in (0, 1): d = 2 * (((k - 1) * width) + (near if side == 0 else width - near)) if k % 2 else 2 * k * width / 2 + (width * .1 if side else 0); dist.append((d, k, side))
        for d, k, side in dist:
            a = d / 343
            if a > secs * .8: continue
            g = keep ** k / (1 + d / 9) * np.exp(-max(0, d - up) / (up * 1.4))              # what goes over the roofs is lost
            for _ in range(int(8 + 30 * scatter * k)):
                i = int((a + rng.exponential(.0016 + scatter * .007 * k)) * SR)
                if i < n: p = np.clip((.75 if side else -.75) * rng.uniform(.3, 1), -1, 1); v = g * rng.normal() / np.sqrt(8 + 30 * scatter * k); y[i] += v * np.array([np.sqrt((1 - p) / 2), np.sqrt((1 + p) / 2)])
        y /= np.sqrt((y ** 2).sum(0).mean()); t = np.arange(n) / SR; late = np.zeros((n, 2))
        for (q0, q1, q2), T in zip(((60, 180, 500), (180, 500, 1400), (500, 1400, 3600), (1400, 3600, 10000)), t60):
            for c in range(2): late[:, c] += noise(n, f, rng, [q0, q1, q2], [-24, 0, -24]) * np.exp(-6.9 * t / T)
        late *= (np.minimum(t / (first + .06), 1) ** 2 * np.clip((secs - t) / .1, 0, 1))[:, None]; late /= np.sqrt((late ** 2).sum(0).mean()); y = y + late * 10 ** (tail_db / 20)
        y = np.fft.irfft(np.fft.rfft(y, axis=0) * fir([60, 200, 800, 2500, 6000, 12000, 20000], [-6, -1, 0, -2, -8, -18, -34], f)[:, None], n, axis=0); return y / np.sqrt((y ** 2).sum(0).mean())
    for name, y in (("ir_towers", street(24, 90, 1.9, (2.0, 1.8, 1.4, .7), 1, .35, -1., .86)), ("ir_street", street(20, 13, .85, (.7, .65, .55, .35), 2, .55, -4., .74)), ("ir_open", street(70, 30, 1.3, (1.3, 1.2, .9, .5), 3, .9, 2., .5, .15))):
        e = np.cumsum((y ** 2).mean(1)[::-1])[::-1]; L = 10 * np.log10(e / e[0] + 1e-12); a, b = np.argmax(L < -5), np.argmax(L < -25); q = 10 ** (-6 / 20); np.save(coupe.OUT + name + ".npy", (y * q).astype(np.float32)); json.dump({"rate": 96, "gain": round(1 / q, 4)}, open(coupe.OUT + name + ".json", "w")); print(f"{name:12s}{len(y) / SR:6.2f} s  reverberation time {3 * (b - a) / SR:.2f} s, half its energy within {np.argmax(L < -3) / SR * 1000:.0f} ms, highest {np.abs(y).max():.2f}")


# ---- what comes now and then
def piece(name, src, a, b, lo, hi=24000., level=-20., fades=(15, 120), clean=0., **more):
    x = raw(src, a, b, lo, hi); x = ends(clear(x, clean, .03, 12) if clean else x, *fades); x *= min(10 ** ((level - top(x)) / 20), .8 / np.abs(x).max()); save(name, x, **more)


PARTIALS = [(643, -2, 2.8), (1129, -9, 2.6), (1690, 0, 2.2), (2311, -1, 1.7), (2985, -2, 1.0), (3718, -11, .8), (3975, -15, .7), (4475, -9, .6), (5133, -22, .5), (5860, -26, .5), (6230, -16, .4)]


def top(x): y = np.r_[np.zeros(SR // 5), x, np.zeros(SR // 2)]; return float(-.691 + 10 * np.log10(blocks(np.stack([y, y], 1), .4, .05).max()))


def do_beasts():
    for i, (a, b) in enumerate(((9.3, 12), (16, 20), (22.9, 26))): piece(f"crow_{i}", "fsd_391841", a, b, 600, clean=1.6, fades=(120, 500))
    for i, (a, b) in enumerate(((5.8, 9), (15.6, 18))): piece(f"gull_{i}", "fsd_331685", a, b, 900, clean=1.6, fades=(20, 300))
    piece("parrots_0", "ia_aporee_64373_74289_ParrotsofSFeverywhere", .5, 6, 1100, level=-21, clean=1.4, fades=(300, 900))
    piece("dog_0", "fsd_317538", .3, 3.3, 220, clean=1.8); piece("dog_1", "fsd_390804", 1.9, 4.3, 220, clean=1.8); piece("dog_2", "fsd_277058", 0, .38, 200, fades=(3, 60))


def do_horns():
    """the foghorns at the bridge (one real one, and the deeper of the pair by playing it slower), an airliner on its way out"""
    piece("foghorn", "fsd_99630", 0, 6.2, 60, 5000, level=-18, fades=(60, 900), rate=48); piece("jet", "fsd_251962", 1, 23, 45, 4000, level=-20, fades=(4000, 6000), rate=36)


def do_bell():
    """a cable car's gong: the partials of a real streetcar's (a gong of brass, struck by a hammer: 643, 1129, 1690, 2310 Hz ...), without the street around it; the page plays the rhythms"""
    t = np.arange(int(1.7 * SR)) / SR; rng = np.random.default_rng(690)
    for i in range(2):
        y = np.zeros(len(t))
        for q, g, d in PARTIALS: q *= 1 + .0006 * i; y += 10 ** ((g + rng.uniform(-2, 2)) / 20) * (np.sin(2 * np.pi * q * t + rng.uniform(0, 6.28)) + .5 * np.sin(2 * np.pi * (q * 1.0022 + .7) * t)) * np.exp(-6.9 * t / d)
        y = y * np.minimum(t / .0006, 1) + burst(len(t), rng, [800, 2500, 6000, 12000], [-10, -2, 0, -8], .0003, .004) * 1.3; y = ends(y, .2, 500); y *= 10 ** ((-18 - top(y)) / 20); save(f"gong_{i}", y, rate=56)


def do_siren():
    """an engine far away: the electronic wail, two rounds of it and a stretch of yelp, through a horn, then through a good half mile of streets"""
    n = int(18.9 * SR); t = np.arange(n) / SR; rng = np.random.default_rng(700); u = np.zeros(n); at = 0.
    for up, down, times in ((1.9, 3.0, 2), (.16, .14, 13), (1.9, 3.0, 1)):
        for _ in range(times): i, j, k = (int(v * SR) for v in (at, at + up, at + up + down)); u[i:j] = np.linspace(0, 1, j - i) ** .6; u[j:k] = np.linspace(1, 0, k - j) ** 1.15; at += up + down
    u = signal.sosfiltfilt(signal.butter(2, 14, fs=SR, output="sos"), u); q = 560 * (1420 / 560) ** u * (1 + .012 * np.tanh((9 - t) / 5)); ph = 2 * np.pi * np.cumsum(q) / SR; y = sum(np.sin(k * ph) / k ** 1.05 for k in (1, 2, 3, 4, 5, 6, 7))
    f = np.fft.rfftfreq(n, 1 / SR); y = np.fft.irfft(np.fft.rfft(y) * fir([200, 450, 800, 1300, 2000, 3200, 6000], [-40, -10, 0, 0, -8, -22, -50], f), n)
    ir = np.load(HOME + "town/ir_towers.npy").mean(1); far = signal.fftconvolve(y, np.r_[np.zeros(int(.13 * SR)), ir])[:n] / np.sqrt((ir ** 2).sum()); y = y * .45 * gusts(n, f, rng, .5, .15, 1.2) + far * gusts(n, f, rng, .3, .1, .8) * .9
    y *= np.interp(t, [0, 3.5, 9, 14, 18.6, 18.9], [0, .55, 1, .6, 0, 0]) ** 1.5; y *= 10 ** ((-20 - top(y)) / 20); save("siren", y, rate=36)


def do_bars():
    """behind a bar's door: people, and music of which mostly the deep half comes through"""
    x = cut(stereo("ia_SSE_Library_AMBIENCE_AMBRest_Cafe_ambience_good_walla_CS_USC"), 110); a = calm(x, 15, (110, 300, 800, 2000, 5000)); y = x[int(a * SR):].mean(1); n, F = int(13 * SR), int(1.5 * SR); y = press(join(y[:n + F], n, F), 3.5); save("loop_people", loud(circle(y, fir([100, 250, 700, 1600, 3500, 9000], [-3, 0, 0, -5, -13, -30], np.fft.rfftfreq(n, 1 / SR))), -26), rate=32)
    for name, make in (("loop_song_0", dance), ("loop_song_1", trio)): y = make(np.random.default_rng(720)); f = np.fft.rfftfreq(len(y), 1 / SR); y = circle(press(y, 2.6), fir([35, 60, 130, 400, 900, 2000, 5000, 12000], [-6, 0, 0, -3, -8, -15, -26, -44], f)); save(name, loud(y, -26), rate=36)


def tone(q, secs, parts, attack, decay, bend=0.):
    t = np.arange(int(secs * SR)) / SR; ph = 2 * np.pi * q * (t + bend * (1 - np.exp(-t / .03)) * .03); return sum(g * np.sin((k + 1) * ph) * np.exp(-t * (1 + .5 * k) / decay) for k, g in enumerate(parts)) * np.minimum(t / attack, 1) * np.clip((secs - t) / .02, 0, 1)


def lay(y, x, at, g=1.): i = int(at * SR); np.add.at(y, (i + np.arange(len(x))) % len(y), x * g)


def hz(m): return 440 * 2 ** ((m - 69) / 12)


def dance(rng):
    """four on the floor at 116, a bass that syncopates, chords on the offbeat; eight bars, two chords each half"""
    b = 60 / 116; n = int(32 * b * SR); y = np.zeros(n); roots = [45, 45, 50, 50, 41, 41, 43, 40]; thirds = [3, 3, 3, 3, 4, 4, 4, 3]
    for i in range(32): L = int(.26 * SR); t = np.arange(L) / SR; lay(y, np.sin(2 * np.pi * (47 * t + 5.2 * (1 - np.exp(-t / .028)))) * np.exp(-t / .11) + burst(L, rng, [800, 3000, 9000], [-6, 0, -8], .0005, .004) * .12, i * b, 1.5); lay(y, burst(int(.08 * SR), rng, [3000, 8000, 14000], [-14, 0, -4], .001, .022), (i + .5) * b + rng.normal() * .002, .20)
    for i in range(1, 32, 2): lay(y, burst(int(.2 * SR), rng, [300, 1200, 4000, 10000], [-10, 0, -3, -14], .002, .06), i * b, .42)
    for bar in range(8):
        r = roots[bar]
        for at, d, up in ((0, .6, 0), (.75, .4, 0), (1.5, .4, 12), (2.0, .3, 0), (2.75, .5, 7), (3.5, .4, 10)): lay(y, tone(hz(r - 12 + up), d * b * 1.15, (1, .6, .35, .2, .1), .006, .35), (bar * 4 + at) * b, .85)
        for at in (.5, 1.5, 2.5, 3.25): [lay(y, tone(hz(r + 12 + k), .16, (1, .5, .4, .3, .2, .1), .004, .12), (bar * 4 + at) * b, .17) for k in (0, thirds[bar], 7, 10)]
    return y


def trio(rng):
    """a bass that walks, a cymbal, a few chords of a piano at 92, a round of eight bars"""
    b = 60 / 92; n = int(32 * b * SR); y = np.zeros(n); bars = [(38, (5, 12, 15, 19)), (43, (4, 10, 14, 17)), (36, (4, 11, 14, 19)), (45, (3, 10, 13, 16)), (38, (3, 10, 14, 17)), (43, (4, 10, 14, 21)), (40, (3, 10, 12, 19)), (45, (4, 10, 13, 19))]
    for k, (r, ch) in enumerate(bars):
        nxt = bars[(k + 1) % 8][0]
        for i, m in enumerate((r, r + 7 if k % 2 else r + 4 - (k == 0), r + 12 if k % 3 == 0 else r + 9, nxt + (1 if k % 2 else -1))): lay(y, tone(hz(m - 0), b * .96, (1, .55, .3, .12, .05), .012, .42, -.02), (k * 4 + i) * b + rng.normal() * .006, 1.)
        for i in range(4):
            lay(y, burst(int(.5 * SR), rng, [2500, 5000, 9000, 14000], [-12, -2, 0, -4], .002, .12), (k * 4 + i) * b + rng.normal() * .003, .13)
            if i % 2: lay(y, burst(int(.3 * SR), rng, [2500, 5000, 9000, 14000], [-12, -2, 0, -4], .002, .07), (k * 4 + i + .667) * b, .09); lay(y, burst(int(.1 * SR), rng, [900, 3500, 9000], [-8, 0, -6], .002, .02), (k * 4 + i) * b, .14)
        for at, d in (((1.667, .5), (3.0, 1.2)) if k % 2 else ((0., 1.5), (2.667, .6))): [lay(y, tone(hz(r + 12 + c), d * b, (1, .5, .28, .18, .08), .003, .55), (k * 4 + at) * b + rng.uniform(0, .012), .20 * rng.uniform(.7, 1.2)) for c in ch]
    return y


def do_crickets():
    """one cricket: the calls of a real one, without the evening round it"""
    x = raw("fsd_134772", 0, 22.4, 2600, 9500); e = np.sqrt(signal.fftconvolve(x ** 2, np.ones(480) / 480, "same") + 1e-12); on = signal.fftconvolve((e > np.percentile(e, 99) * .12).astype(float), np.ones(960) / 960, "same"); x = x * np.clip(on * 1.4 - .2, 0, 1); q = np.flatnonzero(e < np.percentile(e, 60)); a = int(q[q > SR * 1.0][0]); b = int(q[q > a + 9 * SR][0]); save("loop_cricket", loud(x[a:b], -30), rate=32)


if __name__ == "__main__":
    all_ = {"town": ["city", "far", "birds", "wind", "leaves", "hum", "ticks", "walls"], "events": ["mast", "tunnel", "bay", "beasts", "horns", "bell", "siren", "bars", "crickets"]}
    for folder, parts in all_.items():
        for part in parts:
            if not PART or part in PART: to(folder); globals()["do_" + part]()
