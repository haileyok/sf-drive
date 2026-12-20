"""The other cars: what one hears of them from the pavement.   cars.py <raw folder> <out folder> [part ...]

Engines from recordings of a small four-cylinder and of buses (CC0), made to loops where the wave fits onto itself; rolling noise, the electric ones and what is wet are made here."""
import os
import numpy as np
from scipy import signal
from coupe import *


def fitting(x, secs, fade=.25, look=.08):
    """a loop out of an engine that runs evenly: as long as makes its end lie best on its beginning, wave on wave"""
    F = int(fade * SR); n0, w = int(secs * SR), int(look * SR); a = x[:F]; b = x[n0 - w:n0 + w + F]; c = signal.correlate(b, a, "valid") / np.sqrt(np.maximum(signal.fftconvolve(b ** 2, np.ones(F), "valid"), 1e-12) * (a ** 2).sum()); n = n0 - w + int(c.argmax()); r = max(0., float(c.max())); u = np.sin(np.linspace(0, np.pi / 2, F)) ** 2; y = x[:n].copy()
    y[:F] = (x[:F] * u + x[n:n + F] * (1 - u)) / np.sqrt(u ** 2 + (1 - u) ** 2 + 2 * r * u * (1 - u)); print(f"    {n / SR:.3f} s, end on beginning {r:.2f}"); return y


def notch(x, *qs):
    for q in qs: b, a = signal.iirnotch(q, 18, SR); x = signal.filtfilt(b, a, signal.filtfilt(b, a, x))
    return x


def do_engines():
    x = notch(raw("fsd_162514", .1, 8.1, 40), 170, 1184, 1198); y = fitting(even_level(x), 3.6); f = np.fft.rfftfreq(len(y), 1 / SR); save("car_idle", loud(circle(y, fir([40, 110, 150, 185, 230, 400, 1500, 4000, 9000, 16000], [0, 0, -5, -8, -3, 0, -2, -4, -10, -20], f)), -26), rpm=700)
    y = fitting(even_level(raw("fsd_162517", .05, 3.95, 45)), 3.0); f = np.fft.rfftfreq(len(y), 1 / SR); save("car_run", loud(circle(y, fir([40, 120, 500, 1500, 4000, 9000, 16000], [0, 0, 0, -3, -7, -14, -24], f)), -26), rpm=2500)
    y = fitting(even_level(raw("fsd_162510", .05, 4.7, 45)), 3.4); f = np.fft.rfftfreq(len(y), 1 / SR); save("car_pull", loud(circle(y, fir([40, 120, 500, 1500, 4000, 9000, 16000], [0, 0, 1, -4, -10, -18, -30], f)), -26), rpm=2500)
    y = fitting(press(even_level(raw("fsd_54909", 0, 11.7, 32)), 3), 3.6); f = np.fft.rfftfreq(len(y), 1 / SR); save("bus_idle", loud(circle(y, fir([32, 100, 500, 1500, 4000, 9000], [0, 0, 0, -3, -8, -20], f)), -25), rpm=650)
    y = fitting(press(even_level(raw("fsd_107273", 0, 3.15, 36, 7000)), 3), 2.5, .4); f = np.fft.rfftfreq(len(y), 1 / SR); save("bus_run", loud(circle(y, fir([36, 100, 500, 1500, 4000, 9000], [0, 0, 1, 0, -3, -16], f)), -25), rpm=1300)


def do_electric():
    """the soft tone electric cars must make when they are slow, and over it the thin song of motor and gears"""
    n = int(3 * SR); f = np.fft.rfftfreq(n, 1 / SR); t = np.arange(n) / SR; rng = np.random.default_rng(800); y = np.zeros(n)
    for q, g in ((186, -4), (279, 0), (372, -3), (558, -7), (744, -12)):
        for d in (-1 / 3, 0, 2 / 3): y += 10 ** (g / 20) * np.sin(2 * np.pi * (q + d) * t + rng.uniform(0, 6.28)) * (1 if d == 0 else .45)
    y /= rms(y); y += noise(n, f, rng, [120, 350, 900, 2500, 8000], [-14, 0, -4, -14, -34]) * .55; s = np.zeros(n)
    for q, g in ((1240, 0), (2480, -9), (3100, -7), (4650, -15)): s += 10 ** (g / 20) * np.sin(2 * np.pi * q * t + .5 * np.sin(2 * np.pi * t * 2 / 3) + rng.uniform(0, 6.28))
    save("ev_run", loud(y + s / rms(s) * .16, -27))
    y = np.zeros(n)                                                       # a trolley bus: a big motor, its gears, the inverter's steps
    for q, g in ((97, -14), (194, -4), (582, 0), (679, -7), (1164, -4), (1746, -12), (2328, -10)): y += 10 ** (g / 20) * np.sin(2 * np.pi * round(q * 3) / 3 * t + .9 * np.sin(2 * np.pi * t / 3 * 2) + rng.uniform(0, 6.28))
    y = y / rms(y) * rough(n, f, rng, .12, .5, 8) + noise(n, f, rng, [60, 200, 700, 2000, 6000, 12000], [-14, -2, 0, -4, -15, -30]) * .9; save("trolley_run", loud(y, -26))


def do_rolling():
    """tyres of a car that passes: the hump at 1 kHz that every measurement beside a road shows; in the wet the hiss from 2 kHz up"""
    n = int(3.7 * SR); f = np.fft.rfftfreq(n, 1 / SR); rng = np.random.default_rng(820)
    save("tyre_dry", loud(noise(n, f, rng, [40, 100, 160, 300, 650, 950, 1500, 2600, 5000, 10000, 18000], [-14, -9, -5, -5, -1, 0, -5, -11, -19, -34, -48]) * rough(n, f, rng, .10), -24))
    def drop(rng): L = int(rng.uniform(.0015, .008) * SR); t = np.arange(L) / L; return np.sin(2 * np.pi * rng.uniform(1800, 7000) * np.arange(L) / SR) * np.exp(-t * 5) * (1 - np.exp(-t * 20))
    y = noise(n, f, rng, [80, 300, 900, 2000, 4500, 8000, 13000, 20000], [-22, -14, -6, -1, 0, -3, -10, -22]) * rough(n, f, rng, .14); g = press(grains(n, rng, 900, drop, .7), 4); save("tyre_wet", loud(y + g / rms(g) * .4, -24))


def one(name, src, a, b, lo, hi=24000., peak=.7, fades=(4, 60), **more): x = ends(raw(src, a, b, lo, hi), *fades); save(name, x / np.abs(x).max() * peak, **more)


def do_events():
    one("squeak_0", "fsd_104026", .05, 1.5, 700, fades=(120, 500)); one("air_0", "fsd_107272", 4.58, 5.9, 900, fades=(6, 700)); one("air_1", "fsd_107272", 2.94, 3.6, 1500, fades=(6, 300))
    one("horn_0", "fsd_331540", 1.76, 2.55, 220); one("horn_1", "fsd_431841", .37, .90, 300); one("horn_2", "fsd_125520", 4.58, 5.65, 250); one("horn_3", "fsd_331542", 4.22, 5.35, 250); one("horn_4", "fsd_125520", 1.84, 4.35, 250, fades=(4, 200))


def under(x, a, b, over=1.6, floor=.08):
    """takes out what a recording also has between the seconds a and b, where only the street is heard"""
    f, t, Z = signal.stft(x, SR, nperseg=1024, noverlap=768); P = np.abs(Z) ** 2; q = P[:, (t > a) & (t < b)].mean(1)[:, None]; g = np.sqrt(np.maximum(1 - over * q / (P + 1e-22), floor ** 2)); g = signal.convolve2d(g, np.ones((3, 3)) / 9, "same", "symm")
    return signal.istft(Z * g, SR, nperseg=1024, noverlap=768)[1][:len(x)]


def do_doors():
    """a bus at its stop: the air that lets it stand, its doors in and out (the air of one recording, the leaves and the frame of another), and a chime of our own"""
    def with_(x, y, at, g): i = int(at * SR); x = x.copy(); n = min(len(y), len(x) - i); x[i:i + n] += y[:n] * g; return x
    def out(name, x, *fades): x = ends(x, *fades); save(name, press(x, 9) / np.abs(press(x, 9)).max() * .7)
    # opening: air at once, after a good second the leaves are at their stops
    x = under(raw("fsd_379373", .8, 4.0, 130), .1, .5)[int(.50 * SR):int(2.75 * SR)]; y = ends(under(raw("fsd_379372", 0, 2.0, 90), .85, 1.02), 4, 60); out("door_0", with_(x, y[int(1.40 * SR):], 1.30, .9) + with_(np.zeros(len(x)), y[:int(.4 * SR)] * np.linspace(1, 0, int(.4 * SR)) ** .5, .02, .5), 4, 500)
    # closing: without the warning tone of that bus
    x = under(notch(raw("fsd_379373", 7.2, 10.7, 130), 3360, 3484, 4543, 4678, 10101, 10460), .3, .9)[int(.93 * SR):int(3.05 * SR)]; y = ends(under(raw("fsd_379374", .0, 1.9, 70), .6, .95), 4, 100); out("door_1", with_(x, y[int(1.0 * SR):], 1.22, 1.1), 4, 300)
    # the brake that holds it while it stands
    x = under(raw("fsd_360743", 22.4, 25.2, 420), 2.2, 2.7, 1.8, .04)[int(.78 * SR):int(1.75 * SR)]; out("air_2", x, 8, 420)
    # two soft tones out of a small loudspeaker under the roof
    n = int(1.5 * SR); t = np.arange(n) / SR; y = np.zeros(n); rng = np.random.default_rng(850)
    for at, q in ((0, 659.26), (.34, 523.25)):
        k = int(at * SR); u = t[:n - k]
        for m, g, d in ((1, 1, .62), (2, .32, .34), (3, .16, .2), (4.02, .07, .11), (5.4, .05, .05)): y[k:] += g * np.sin(2 * np.pi * q * m * u) * np.exp(-u / d * 2.2) * np.minimum(u / .004, 1)
    h = np.zeros(int(.22 * SR)); h[0] = 1; e = np.arange(len(h)) / SR; h += rng.standard_normal(len(h)) * np.exp(-e / .035) * (e > .004) * .012      # the room inside
    y = signal.fftconvolve(y, h)[:n]; f = np.fft.rfftfreq(2 * n, 1 / SR); y = np.fft.irfft(np.fft.rfft(np.tanh(y * .9), 2 * n) * fir([200, 400, 700, 1500, 3500, 6000, 9000], [-20, -5, 0, 1, 0, -8, -24], f))[:n]; y = ends(y, 1, 300); save("chime", y / np.abs(y).max() * .5)



if __name__ == "__main__":
    for part in PART or ["engines", "electric", "rolling", "events", "doors"]: globals()["do_" + part]()
