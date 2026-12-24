/** `?bench`: tries out on this very card what each part of the picture costs, and what it would cost done otherwise, and writes it into the reports. Takes about a minute; the page says so. */
import type { Live } from "./live";
import type { Renderer } from "./renderer";

export async function bench(r: Renderer, live: Live, say: (s: string) => void, tell: (what: string, data: object) => void): Promise<void> {
  const wait = (n: number) => new Promise<void>((go) => { const f = () => (n-- > 0 ? requestAnimationFrame(f) : go()); f(); }), share = live.share, thrift = live.thrift, out: Record<string, Record<string, number>> = {};
  const code: [string, [string, string][]][] = [["as it is", []], ["whole materials", [["const PLAIN = true;", "const PLAIN = false;"]]], ["long rays", [["const REACH = 80.0;", "const REACH = 1e30;"]]], ["short rays", [["const REACH = 80.0;", "const REACH = 30.0;"]]], ["no mirrors", [["fn send_(what0: u32) -> bool {", "fn send_(what0: u32) -> bool { if (what0 == 0u) { return false; }"]]], ["no light", [["fn send_(what0: u32) -> bool {", "fn send_(what0: u32) -> bool { if (what0 == 1u) { return false; }"]]], ["nothing sent", [["fn send_(what0: u32) -> bool {", "fn send_(what0: u32) -> bool { if (what0 < 3u) { return false; }"]]]];
  let k = 0; const all = code.length + 5, one = async (name: string) => { say(`measuring this card: ${++k} of ${all}, ${name}`); await wait(40); live.times = {}; await wait(110); out[name] = Object.fromEntries(Object.entries(live.times).map(([a, b]) => [a, Math.round(b * 100) / 100])); };
  for (const [name, change] of code) { await live.rays(change); await one(name); } await live.rays([]);
  for (const [name, s, t] of [["share 0.25", 0.25, 2], ["share 0.35", 0.35, 2], ["share 0.5", 0.5, 2], ["share 0.35, all rays", 0.35, 1], ["share 0.35, few rays", 0.35, 4]] as const) { live.share = s; live.thrift = t; await one(name); }
  live.share = share; live.thrift = thrift; tell("engine-bench", { size: [r.width, r.height], card: out }); say("measured, thank you: it is in the reports");
}
