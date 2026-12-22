import { NIGHT } from "../core/accents";

/**
 * How bright it is in a shop, for things that stand in it: the same sums as `roomLamps` in window.ts. `byte` is the 15th column of WORK/shops.json
 * (kind * 23 + 0..22), `hours` and `night` are those of Env.
 *
 * Returns what a white surface in the room sends back from the lamps (rgb, scene units: albedo times this is the emission of a thing in the shop).
 * By day a surface in the room gets about SHOP_DAY of the sky's light, right behind the glass twice as much; the sun comes in through the panes, they cast no shadow.
 */
export function shopLight(byte: number, hours: number, night: number, glow = 1): [number, number, number] {
  const fr = (v: number) => v - Math.floor(v), k = byte > 252 ? 11 : Math.min(10, Math.floor(byte / 23)), t = hours < 12 ? hours + 24 : hours;
  const X = fr(byte * 0.618034), Y = fr(byte * 0.754878), Z = fr(byte * 0.56984), W = fr(byte * 0.819173);
  const dim = k === 8 || k === 3, cool = k === 0 || k === 4 || k === 7 || byte === 254, bar = k === 8;
  const close = bar ? 25.6 + 0.5 * X : k === 3 || k === 4 || k === 7 ? 21.8 + 1.8 * X : k === 2 ? 18.5 + 3 * X : 18.6 + 2.6 * X * X;
  const open = k === 11 ? (t > 23.5 && t < 30 ? 0.5 : 1) : k === 10 ? (Z >= 0.88 ? 0.02 : 0) : t < close || t > (bar ? 39 : 31.5) + 2 * Y ? 1 : Z >= 0.88 ? 0.03 : Z >= 0.7 ? 0.006 : 0;
  const [a, b] = cool ? [[1, 0.9, 0.74], [0.94, 0.98, 1]] : dim ? [[1, 0.63, 0.34], [1, 0.74, 0.48]] : [[1, 0.7, 0.42], [1, 0.86, 0.68]];
  const e = 0.8 * open * (dim ? 0.06 : cool ? 0.12 : 0.13) * 2 ** (-1.3 * fr(Z * 7)) * glow * (0.3 + (NIGHT.shop - 0.3) * night);
  return [0, 1, 2].map((i) => (a[i] + (b[i] - a[i]) * W) * e) as [number, number, number];
}
export const SHOP_DAY = 0.2;
