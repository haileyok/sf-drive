"""Sheet of Coit Tower: the whole round of the shaft (angle to the right, 0..1) by its height (15.2 to 57.8 m above the base, up): cast concrete in lifts, with rain
marks, and what the floodlights at its foot throw on it at night.

  tools/py.sh coit_sheets.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import textures as T
from textures import np, nd, noise, blur, normal, save
T.R = R = np.random.default_rng(1933)
N, Z0, Z1, LIFT = 1024, 15.2, 57.8, 1.76


def main():
    a = (np.arange(N) + .5) / N            # share of the round
    z = Z1 - (np.arange(N) + .5) / N * (Z1 - Z0)
    a, z = np.meshgrid(a, z)
    grain = nd.gaussian_filter(R.standard_normal((N, N)), .8, mode="wrap")
    grain /= grain.std()
    slow, mid = noise(N, 2.4), noise(N, 1.8, 5)
    lift = np.floor((z - 15.9) / LIFT).astype(int)
    flute = np.floor(a * 24 + .5).astype(int) % 24
    tone = 1 + R.normal(0, .030, 40)[lift] + R.normal(0, .022, (40, 24))[lift, flute]
    c = .70 * tone * (1 + .035 * grain + .16 * (slow - .5) + .10 * (mid - .5))
    f = np.abs((z - 15.9) / LIFT - np.round((z - 15.9) / LIFT)) * LIFT
    joint = np.exp(-(f / .035) ** 2) * (z < 43.2) * (.55 + .45 * noise(N, 1.6, 4))
    va = np.abs(a * 24 + .5 - np.round(a * 24 + .5)) / 24 * 31.9
    arris = np.exp(-(va / .04) ** 2) * (z < 43.2) * .35
    c *= 1 - .42 * np.clip(joint + arris, 0, 1)
    # rain: under the ledges, along the ribs, from the sills
    wob = nd.gaussian_filter(R.standard_normal((N, N)), (30, 2), mode="wrap")
    wob = wob / wob.std() * .0006
    s = np.zeros((N, N))
    for top, L, k, n in ((57.7, 2.2, .30, 60), (53.7, 2.6, .34, 90), (51.5, 1.8, .30, 60), (43.3, 6.0, .30, 90), (57.7, 14, .12, 30), (40, 20, .10, 40)):
        for _ in range(n):
            x, w, l = R.uniform(0, 1), R.uniform(.0006, .004), L * R.uniform(.3, 1)
            d = np.abs((a + wob - x + .5) % 1 - .5)
            y = top - z
            s += np.exp(-(d / w) ** 2) * R.uniform(.3, 1) * k * np.where(y >= 0, np.clip(1 - y / l, 0, 1), 0)
        y = top - z
        s += k * .9 * np.where((y >= 0) & (y < L), np.clip(1 - y / (L * (.12 + .4 * noise(N, 1.8, 3)[:1])), 0, 1), 0)
    bay = np.abs((a * 8 + .5) % 1 - .5) * 2     # 1 between two arches
    s += .20 * np.clip((bay - .62) / .2, 0, 1) * np.clip((z - 44) / 2, 0, 1) * np.clip((52.5 - z) / 2, 0, 1) * noise(N, 1.7, 3)
    s = np.clip(s, 0, 1)[..., None]
    c = c[..., None] * (1 + (noise(N, 2.2)[..., None] - .5) * np.array([.05, 0, -.08])) * (1 - .62 * s * np.array([.94, 1, 1.05]))
    h = .0006 * grain + .010 * (mid - .5) - .010 * joint
    # floodlights: four groups at the foot, aimed up; a little warmer than the moon
    e = np.exp(-(z - 17) / 34) * (1 - .55 * np.exp(-(z - 15.2) / 1.6)) * (.86 + .14 * np.cos(2 * np.pi * (a * 4 + .5)))
    e = e * (.86 + .14 * np.cos(2 * np.pi * (a * 24))) * np.where(np.abs(z - 43.3) < .15, .55, 1)
    e = np.clip(e[..., None] * np.array([1, .86, .64]) * c / .62, 0, 1)
    save("coit", c, 1, np.clip(.78 + .1 * s[..., 0], 0, 1), 0, normal(h, 1 / .036 * .9), e=e, q=70, nq=64)


main()
