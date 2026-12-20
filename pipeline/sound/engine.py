"""The coupe's engine: a flat-six, worked out from its firings, not from oscillators.

Even firing, 1-6-2-4-3-5: every 120 degrees of crank a cylinder, left and right bank in turn. Each opening exhaust valve lets a pulse of gas go (blowdown, then what
the piston pushes out). The pulses of one bank meet in its collector and go through cat, silencer and tail pipe, whose lengths give fixed resonances; the two sides are
joined only in part, so orders 1.5, 4.5, 7.5 (one bank alone) stand beside 3, 6, 9 (both), as in recordings of real ones. No two cycles are alike. The gas roars with the
pulses. Beside the exhaust there is the engine itself: intake with its plenum, valves, injectors, chains.

All loops are made on a circle (a whole number of cycles, filters by FFT), so their joins cannot be heard, and all begin at the same crank angle: played at one common
speed they stay in step while one fades into the other.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools/sound"))
from lab import SR, rms, db

NOISE_EX = 1.
OVER = 2                                                        # worked out at 96 kHz
RATE = SR * OVER
BANK = np.array([0, 1, 0, 1, 0, 1])
STRONG = np.array([1.0, .93, 1.05, .97, .94, 1.04])             # the six are never quite alike: half orders
LATE = np.array([0., .20, .34, .08, .52, .30]) * 1e-3           # seconds of pipe to the collector


def fir(freqs, gains_db, f):
    """gains given in dB at some frequencies -> response with least phase"""
    n = (len(f) - 1) * 2; g = np.interp(np.log(np.maximum(f, 1)), np.log(freqs), gains_db) * np.log(10) / 20
    c = np.fft.irfft(g, n); w = np.zeros(n); w[0] = 1; w[1:n // 2] = 2; w[n // 2] = 1
    return np.exp(np.fft.rfft(c * w))


def modes(f, list_):
    """resonances (Hz, sharpness, dB) as a chain of bells: response with least phase"""
    s = 1j * f; H = np.ones(len(f), complex)
    for f0, q, g in list_:
        a = 10 ** (g / 40); H *= (f0 ** 2 - f ** 2 + s * f0 * a / q) / (f0 ** 2 - f ** 2 + s * f0 / (a * q))
    return H


def pipe(f, metres, back, c=560., loss=5200.):
    """what a pipe adds: the wave runs up and down in it, losing its high part"""
    r = back * np.exp(-f / loss); return (1 - np.abs(back) * .5) / (1 + r * np.exp(-2j * np.pi * f * 2 * metres / c))


def noise(n, f, rng, freqs, gains_db):
    """noise on a circle with a given spectrum"""
    z = np.fft.rfft(rng.standard_normal(n)); y = np.fft.irfft(z * 10 ** (np.interp(np.log(np.maximum(f, 1)), np.log(freqs), gains_db) / 20), n); return y / rms(y)


# what one hears of the exhaust some metres behind it: set against recordings by engine_fit.py, which writes this file
CURVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine_curve.json")
FIT_EX = tuple(json.load(open(CURVE))) if os.path.exists(CURVE) else ([20, 24000], [0, 0])


def pulses(n, cycles, rpm, load, rng, spread=1.):
    """gas that leaves each bank's collector over time (two rows), on a circle of n samples"""
    T = n / cycles; per = 120 / rpm; Q = np.zeros((2, n))
    idle = np.clip((1700 - rpm) / 900, 0, 1)
    vary = (.03 + .05 * idle + .10 * (1 - load)) * spread; shake = (.0005 + .0009 * idle + .0008 * (1 - load)) * spread
    slow = np.convolve(np.tile(rng.standard_normal(cycles * 6), 3), np.array([1, 2, 3, 2, 1]) / 4.36, "same")[cycles * 6:cycles * 12]
    hard = np.clip(load * .75 + .27 * rpm / 7000, .2 + .1 * np.clip((rpm - 1500) / 2000, 0, 1), 1.05)     # a strong pulse grows steep on its way, a weak one stays round
    rise = .33e-3 / hard ** 1.5
    fall = .9e-3 + per * (.030 + .012 * load)                    # blowdown: partly its own time, partly the turning of the crank
    push = per * .29                                             # the piston drives the rest out for some 200 degrees
    kick, rest = load ** .8 * 1.0 + .05, .10 + .20 * load + .07 * np.clip(rpm / 7000, 0, 1)
    suck = (1 - load) * .34                                      # closed throttle: thin gas in the cylinder, so the pipe's gas falls in first
    L = int((push * 1.3 + fall * 6 + .004) * RATE); t = np.arange(L) / RATE
    for c in range(cycles):
        for k in range(6):
            i = c * 6 + k; a = STRONG[k] * (1 + vary * (rng.standard_normal() * .8 + slow[i] * .6)); w = 1 + .16 * rng.standard_normal() * (vary * 4)
            at = (c + k / 6) * T + (LATE[k] + shake * per * rng.standard_normal() * 6) * RATE; i0 = int(np.floor(at)); u = t - (at - i0) / RATE
            v = np.maximum(u, 0); b = (1 - np.exp(-(v / rise) ** 2)) * np.exp(-v / (fall * w))
            h = np.where((u > 0) & (u < push * 1.25), np.sin(np.pi * np.clip(u / (push * 1.25), 0, 1)) ** 2, 0)
            y = a * (kick * b + rest * h) - suck * a * (1 - np.exp(-(v / (rise * .8)) ** 2)) * np.exp(-v / (fall * .5)) * (1 + .3 * rng.standard_normal())
            j = (i0 + np.arange(L)) % n; np.add.at(Q[BANK[k]], j, y)
    return Q


def exhaust(rpm, load, cycles, seed=1, fit=None, wide=0.):
    """(wave at 48 kHz on a circle, cycles a second); wide: how far the two tail pipes stand apart, 0 = one channel, else (n, 2)"""
    rng = np.random.default_rng(seed + int(rpm)); n = int(round(cycles * 120 / rpm * SR)) * OVER; f = np.fft.rfftfreq(n, 1 / RATE)
    Q = pulses(n, cycles, rpm, load, rng); flow = Q.copy()
    F = np.fft.rfft(Q, axis=1); w = 2j * np.pi * f
    head = pipe(f, .42, .42) * pipe(f, .74, -.30)                 # primaries, collector to cat
    sideL = modes(f, [(92, 1.6, 5), (188, 3, 4), (322, 4, 6), (505, 5, 4.5), (770, 5, 6), (1130, 6, 5), (1720, 6, 4), (2650, 5, 3), (4100, 4, 2)]) * pipe(f, .52, .38, 480)
    sideR = modes(f, [(97, 1.6, 5), (201, 3, 4), (341, 4, 5.5), (468, 5, 4), (735, 5, 6.5), (1190, 6, 5), (1640, 6, 4), (2820, 5, 3), (3850, 4, 2)]) * pipe(f, .55, .38, 480)
    lp = 1 / (1 + 1j * f / 2600)                                  # cat and silencer
    own, other = 1., .30                                          # how far the sides are joined
    left = (own * F[0] + other * F[1] * np.exp(-w * .0011)) * sideL; right = (own * F[1] + other * F[0] * np.exp(-w * .0011)) * sideR
    right = right * .80 * np.exp(-w * .00045)
    tone, apart = (left + right) * head * lp * w / 2000, (left - right) * head * lp * w / 2000      # the open end sounds like the change of the flow
    # the roar: turbulence as strong as the gas is fast at that moment
    env = np.maximum(flow, 0); env = np.fft.irfft(np.fft.rfft(env, axis=1) / (1 + 1j * f / 700), n); env = np.maximum(env, 0) / (env.max() + 1e-9)
    hiss = sum(noise(n, f, rng, [60, 200, 500, 1500, 4000, 9000, 20000], [-26, -9, -2, 0, -4, -11, -22]) * (.12 + env[b] ** 1.2) for b in (0, 1))
    y = np.fft.irfft(tone, n); r = np.fft.irfft(np.fft.rfft(hiss) * (.6 + .4 * sideL) * (1 + .5 * head), n)
    much = (.045 + .10 * load * (rpm / 6000) + .05 * (1 - load)) * NOISE_EX
    level = 1 / rms(y); y = y * level + r / rms(r) * much * 2.2; shape = fir(*(fit or FIT_EX), f); y = np.fft.irfft(np.fft.rfft(y) * shape, n)
    if not wide: return down(y), cycles / (n / RATE)
    r2 = np.fft.irfft(np.fft.rfft(sum(noise(n, f, rng, [60, 200, 500, 1500, 4000, 9000, 20000], [-26, -9, -2, 0, -4, -11, -22]) * (.12 + env[b] ** 1.2) for b in (0, 1))) * (.6 + .4 * sideR), n)
    side = np.fft.irfft((np.fft.rfft(np.fft.irfft(apart, n) * level + r2 / rms(r2) * much * 2.2)) * shape * (1j * f / 150) / (1 + 1j * f / 150), n) * wide      # deep tones come from both alike
    return np.stack([down(y + side), down(y - side)], 1), cycles / (n / RATE)


def down(y):
    """to 48 kHz, on the circle"""
    F = np.fft.rfft(y); m = len(y) // OVER; G = F[:m // 2 + 1].copy(); fr = np.fft.rfftfreq(m, 1 / SR); G *= np.clip((23500 - fr) / 2500, 0, 1) * np.clip((fr - 14) / 10, 0, 1); return np.fft.irfft(G, m) / OVER


def bay(rpm, load, cycles, seed=5):
    """intake, valves, injectors, chains, as heard through the lid"""
    rng = np.random.default_rng(seed + int(rpm) * 3 + int(load * 7)); n = int(round(cycles * 120 / rpm * SR)) * OVER; f = np.fft.rfftfreq(n, 1 / RATE); T = n / cycles; per = 120 / rpm; w = 2j * np.pi * f
    # ---- intake: each cylinder draws for some 230 degrees; the two plenums hang on one throttle
    Q = np.zeros((2, n)); L = int(per * .36 * RATE); u = np.arange(L) / L; shape = np.sin(np.pi * u) ** 1.4 * (1 - .35 * u); shape[-max(4, L // 40):] *= np.linspace(1, 0, max(4, L // 40))
    for c in range(cycles):
        for k in range(6):
            i0 = int((c + k / 6 + .42) * T + rng.standard_normal() * .0012 * T); np.add.at(Q[BANK[k]], (i0 + np.arange(L)) % n, STRONG[::-1][k] * (1 + .04 * rng.standard_normal()) * shape)
    F = np.fft.rfft(Q, axis=1); mix = F[0] + .72 * F[1] * np.exp(-w * .0007)
    plenum = modes(f, [(118, 2, 6), (235, 4, 8), (412, 5, 9), (655, 6, 8), (905, 7, 9), (1280, 7, 8), (1900, 6, 5), (3000, 4, 3)]) / (1 + (1j * f / 1500)) ** 1.0
    draw = np.fft.irfft(mix * plenum * w / 1500, n); draw /= rms(draw)
    fl = np.abs(Q).sum(0); fl /= fl.max(); rush = noise(n, f, rng, [80, 300, 800, 2000, 5000, 12000, 20000], [-20, -6, 0, -3, -9, -18, -28]) * (.3 + fl)
    # ---- iron: every valve that lands, every injector that shuts rings the case
    hits = np.zeros((3, n))
    for c in range(cycles):
        for k in range(6):
            b = (c + k / 6) * T
            for ang, row, a in ((.335, 0, 1.), (.655, 0, .85), (.005, 2, .9), (.47, 1, 1.0), (.485, 1, .6)):
                j = int(b + ang * T + rng.standard_normal() * .0009 * T) % n; hits[row, j] += a * STRONG[(k * 5 + row) % 6] ** 2 * np.exp(rng.standard_normal() * .28) * rng.choice((-1, 1), p=(.25, .75))
    ring = lambda seed_, lo, hi, m, t60: sum(np.fft.rfft(np.exp(-np.arange(int(.03 * RATE)) / RATE * 6.9 / (t60 * r.uniform(.6, 1.5))) * np.sin(2 * np.pi * r.uniform(lo, hi) * np.arange(int(.03 * RATE)) / RATE) * r.uniform(.3, 1), n) for r in [np.random.default_rng(seed_ + i) for i in range(m)])
    iron = np.fft.irfft(np.fft.rfft(hits[0]) * ring(40, 1500, 6500, 26, .006) + .8 * np.fft.rfft(hits[1]) * ring(80, 3800, 10500, 22, .003) + 1.1 * np.fft.rfft(hits[2]) * ring(120, 350, 1700, 14, .010), n); iron /= rms(iron)
    # ---- chains and gears: high orders, never quite steady
    cyc = np.arange(n) / T; wob = np.cumsum(noise(n, f, rng, [2, 8, 30, 100], [0, -6, -30, -80])) / RATE * 14; wob -= np.linspace(0, wob[-1], n)
    whine = sum(a * np.sin(2 * np.pi * (o * 2 * cyc + wob * o / 20) + p) * (1 + .3 * np.sin(2 * np.pi * 2 * cyc + p)) for o, a, p in ((19, 1, 0), (24, .7, 1), (38, .45, 2), (57, .2, 3))); whine /= rms(whine)
    fan = noise(n, f, rng, [100, 400, 1200, 4000, 12000], [-10, 0, -2, -10, -24])
    s = rpm / 6000
    y = draw * (.12 + .95 * load * s ** .6) + rush / rms(rush) * (.05 + .30 * load * s) + iron * (.30 + .10 * s) + whine * .035 * (.4 + s) + fan * .10 * s ** 1.2
    return down(y), cycles / (n / RATE)
