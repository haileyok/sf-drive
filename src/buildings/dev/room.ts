/**
 * node room.js <dir with building tiles> [share | city] [furniture.bin]: how full the buffers of houses.ts get. Builds the whole city in every form, then stands on every 64 m of it and adds up what
 * lies within the reach of each. `city`: only whether the whole city fits in from afar, in a few seconds; it has to, or houses are missing (exit code 1 above 80 %). `share`: how many of the houses next to the camera can be seen from the street at all, as counted in the game.
 */
import { readFileSync, readdirSync } from "node:fs";
import { TILE, X0, X1, Z0, Z1 } from "../../core/extent";
import { buildTile, furnish } from "../index";
import { PER, ROOM } from "../space";
import { ROW, type TileJson } from "../types";

const [dir, share = "0.55", goods] = process.argv.slice(2), city = share === "city", KEEP = [156, 625, 1750, 1e9], FINE = 46;
/** vertices and indices of walls, glass, panes */
type Sum = number[];
const add = (a: Sum, b: Sum, k = 1) => { for (let i = 0; i < 6; i++) a[i] += b[i] * k; }, none = (): Sum => [0, 0, 0, 0, 0, 0];
const tiles: { x: number; z: number; by: Sum[]; houses: { front: number[]; box: number[]; by: Sum[] }[] }[] = [];
const count = (made: ReturnType<typeof buildTile>): Sum => {
  const s = none();
  for (const m of made) { const k = m.name.startsWith("facade_panes") ? 4 : m.name.startsWith("facade_glass") ? 2 : 0; s[k] += m.vertexCount; s[k + 1] += m.index.length; }
  return s;
};
if (goods) await furnish(`data:;base64,${readFileSync(goods).toString("base64")}`);
for (const f of readdirSync(dir).filter((n) => /^-?\d+_-?\d+\.json$/.test(n))) {
  const json = JSON.parse(readFileSync(`${dir}/${f}`, "utf8")) as TileJson, [i, j] = f.slice(0, -5).split("_").map(Number);
  if (city) { tiles.push({ x: 0, z: 0, by: [none(), none(), none(), count(buildTile(json, 3))], houses: [] }); continue; }
  const one = buildTile(json, 1, { rows: true }), T = (one.pop(), one.pop()!).attributes.table.data, t = { x: i * TILE, z: j * TILE, by: [none(), count(one), count(buildTile(json, 2)), count(buildTile(json, 3))], houses: [] as (typeof tiles)[0]["houses"] };
  for (let k = 0; k < T.length; k += ROW) {
    const at = (o: number) => [T[k + o] + t.x, T[k + o + 2] + t.z, T[k + o + 3] + t.x, T[k + o + 5] + t.z];
    if (T[k + 10] > T[k + 7]) t.houses.push({ front: at(1), box: at(7), by: [count(buildTile(json, 0, { ids: [T[k]] })), count(buildTile(json, 0, { ids: [T[k]], fine: true }))] });
  }
  tiles.push(t);
}
const whole = none(); let short = false;
for (const t of tiles) add(whole, t.by[3]);
for (const [i, name] of ["walls", "glass"].entries()) for (const [o, what] of ["vertices", "indices"].entries()) {
  const n = whole[i * 2 + o], room = ROOM[3][i] * (o ? PER[3] : 1); short ||= n > room * 0.8;
  console.log(`the whole city from afar, ${name}, ${what}: ${(n / 1e3).toFixed(0)} of ${(room / 1e3).toFixed(0)} thousand, ${((100 * n) / room).toFixed(0)} %`);
}
if (short) console.log("TOO FULL: more in ROOM (space.ts), above 100 % the houses that come last are missing");
if (short || city) process.exit(short ? 1 : 0);
const away = (b: number[], x: number, z: number) => Math.hypot(Math.max(b[0] - x, 0, x - b[2]), Math.max(b[1] - z, 0, z - b[3]));
const most = [0, 1, 2, 3].map(() => Array.from({ length: 6 }, () => [0, 0, 0])), k = (n: number) => (n / 1e3).toFixed(0).padStart(6);
let all: Sum[] = [];
for (let z = Z0; z < Z1; z += 64) for (let x = X0; x < X1; x += 64) {
  const S = [none(), none(), none(), none()];
  for (const t of tiles) {
    const d = away([t.x, t.z, t.x + TILE, t.z + TILE], x, z);
    for (const l of [1, 2, 3]) if (d < KEEP[l]) add(S[l], t.by[l]);
    if (d < KEEP[0]) for (const h of t.houses) { if (away(h.box, x, z) < KEEP[0]) add(S[0], h.by[0], Number(share)); if (away(h.front, x, z) < FINE) add(S[0], h.by[1]); }
  }
  S.forEach((s, l) => s.forEach((n, i) => { if (n > most[l][i][0]) most[l][i] = [n, x, z]; }));
  all.push(S.flat());
}
console.log("thousands of vertices and indices: at the fullest place (x, z), and at the place that is fuller than 99 of 100");
for (const l of [0, 1, 2, 3]) for (const [i, name] of ["walls", "glass", "panes"].entries()) {
  const p = (o: number) => all.map((s) => s[l * 6 + i * 2 + o]).sort((a, b) => a - b)[Math.floor(all.length * 0.99)], [v, n] = [most[l][i * 2], most[l][i * 2 + 1]];
  if (v[0]) console.log(["near", "level 1", "level 2", "level 3"][l].padEnd(8), name, `${k(v[0])} (${v[1]}, ${v[2]}) ${k(n[0])}   ${k(p(0))} ${k(p(1))}`);
}
