// under.mjs <x.cpuprofile> <function name> [n]: what runs below that function, ms per frame (jitless.mjs writes the profiles)
import { readFileSync } from "node:fs";
const [f, name, n = 40] = process.argv.slice(2), P = JSON.parse(readFileSync(f, "utf8")), N = +readFileSync(f.replace(".cpuprofile", ".frames"), "utf8");
const by = new Map(P.nodes.map((q) => [q.id, q])), self = new Map(); P.samples.forEach((s, i) => self.set(s, (self.get(s) ?? 0) + P.timeDeltas[i] / 1000));
const key = (q) => (q.callFrame.functionName || "(anon)") + ":" + (q.callFrame.lineNumber + 1), S = new Map(), T = new Map(); let sum = 0;
const walk = (id, seen, inside) => { const q = by.get(id), k = key(q), on = inside || q.callFrame.functionName === name; let t = self.get(id) ?? 0; if (on) { S.set(k, (S.get(k) ?? 0) + t); } let all = t; const s2 = on ? new Set([...seen, k]) : seen; for (const c of q.children ?? []) all += walk(c, s2, on); if (on && !seen.has(k)) T.set(k, (T.get(k) ?? 0) + all); if (on && !inside) sum += all; return all; };
const kids = new Set(P.nodes.flatMap((q) => q.children ?? [])); for (const q of P.nodes) if (!kids.has(q.id)) walk(q.id, new Set(), false);
const list = (m) => [...m].sort((a, b) => b[1] - a[1]).slice(0, +n).map(([k, t]) => (t / N).toFixed(2) + " " + k);
console.log(name, (sum / N).toFixed(2), "ms per frame of", N); const a = list(S), b = list(T); for (let i = 0; i < Math.max(a.length, b.length); i++) console.log("  " + (a[i] ?? "").padEnd(60), b[i] ?? "");
