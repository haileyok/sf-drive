// turns.mjs <data folder> <out.json>: every way across a junction as the page makes it (src/world/traffic/network.ts), for pipeline/turns.py
import { readFileSync, writeFileSync } from "node:fs";
const [data, out] = process.argv.slice(2);
const { Network, turnKey } = await import("../src/world/traffic/network.ts");
const g = JSON.parse(readFileSync(data + "/roadgraph.json")), s = JSON.parse(readFileSync(data + "/signals.json"));
const n = new Network(g, s.intersections.flatMap((i) => i.approaches ?? []));
const r = (a) => Array.from(a, (v) => +v.toFixed(3));
const all = n.paths.filter((p) => p.turn).map((p) => {
  const { from, to, way } = p.turn, a = from.pts, b = to.pts, u = Math.hypot(a.at(-2) - a.at(-4), a.at(-1) - a.at(-3)), v = Math.hypot(b[2] - b[0], b[3] - b[1]);
  return { key: turnKey(from, to), way, pts: r(p.pts), u: r([(a.at(-2) - a.at(-4)) / u, (a.at(-1) - a.at(-3)) / u]), v: r([(b[2] - b[0]) / v, (b[3] - b[1]) / v]), ways: from.lane.turns.length };
});
writeFileSync(out, JSON.stringify(all)); console.log(all.length, "turns,", n.lanes.length, "lanes");
