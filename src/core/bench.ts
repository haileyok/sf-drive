import type { Engine } from "@babylonjs/core/Engines/engine";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { AbstractMesh } from "@babylonjs/core/Meshes/abstractMesh";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import { hold } from "./lag";
import type { Post } from "./post";
import { tell } from "./report";
import { view } from "./view";

/**
 * &bench in the address: the page measures what each part of a picture costs on this very computer and tells the server it came from (report.ts). What is dear on one card is cheap on
 * another, and nobody can look at that from outside. Every part is left out by turns; of the scene's parts it also finds out what remains when none of their pixels is drawn.
 */
interface Game { engine: Engine; scene: Scene; post: Post; shadows: CascadedShadowGenerator; sunMaps: { frame(): void }; houses: { allFaces: boolean } }

const VIEWS: Record<string, string> = {
  hero: "t=16&x=-1503&z=-240&yaw=80&h=1.7", canyon: "t=12.5&x=1235&z=1000&yaw=10&pitch=6&h=1.7", columbus: "t=21&x=812&z=2180&yaw=142&pitch=2&h=1.7",
};
const KINDS: [string, RegExp][] = [
  ["leaves, depth", / fore/], ["trees", /^(tree|palm)/], ["far trees", /^far (trees|tree|palm)|impostor/], ["houses near", /^houses near/], ["houses far", /^houses/], ["items", /^items/],
  ["grass", /^grass|ivy/], ["ground", /^ground|^far ground/], ["landmarks", /^landmark|primitive/], ["people", /^figure|^crowd|^rider/], ["far away", /^far city|^backdrop|^bridge|^hill/], ["sky", /^sky/], ["props", /^props/], ["other", /./],
];
/** pictures in a row, as many as it takes the sun's maps to come round */
const RUN = 4, ROUNDS = 6;
const middle = (l: number[]): number => l.sort((a, b) => a - b)[l.length >> 1] ?? NaN, two = (v: number): number => +v.toFixed(2);

export async function bench(g: Game, go: (q: string) => Promise<void>): Promise<void> {
  const { scene, engine, post, shadows } = g, gl = engine._gl as WebGL2RenderingContext;
  const box = document.createElement("div"), say = (s: string) => { box.textContent = s; };
  box.style.cssText = "position:fixed;left:50%;top:50%;transform:translate(-50%,-50%);padding:18px 26px;border-radius:12px;background:#000c;color:#fff;font:17px/1.5 system-ui;max-width:30em;text-align:center;z-index:99";
  document.body.append(box);
  let off = "", cut = false, sun = false;
  const kind = (m: AbstractMesh) => KINDS.find(([, re]) => re.test(m.name))![0], done = new WeakSet<AbstractMesh>();
  const map = shadows.getShadowMap()!, draws = map.render;
  const small = () => { gl.enable(gl.SCISSOR_TEST); gl.scissor(0, 0, 1, 1); };
  map.render = function (this: unknown, ...a: never[]) { if (off === "sun's maps") return; sun = true; try { return draws.apply(this as never, a as never); } finally { sun = false; } } as never;
  const wrap = () => {
    for (const m of scene.meshes) {
      if (done.has(m)) continue;
      done.add(m);
      const k = kind(m), o = (m as Mesh).render as (...a: unknown[]) => unknown;
      (m as unknown as { render: (...a: unknown[]) => unknown }).render = function (...a) {
        if (sun || k !== off) return o.apply(m, a);
        if (!cut) return m;
        small();
        try { return o.apply(m, a); } finally { gl.disable(gl.SCISSOR_TEST); }
      };
    }
  };
  const tick = () => new Promise<void>((r) => { const c = new MessageChannel(); c.port1.onmessage = () => { c.port1.close(); r(); }; c.port2.postMessage(0); });
  /** milliseconds for each of a few pictures in a row, from the first word to the card until it has drawn the last */
  const run = async () => {
    const t = performance.now();
    for (let i = 0; i < RUN; i++) { g.sunMaps.frame(); scene.render(); }
    const own = performance.now() - t, s = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0)!;
    gl.flush();
    while (gl.getSyncParameter(s, gl.SYNC_STATUS) !== gl.SIGNALED && performance.now() - t < 5000) await tick();
    gl.deleteSync(s);
    return [(performance.now() - t) / RUN, own / RUN];
  };
  /** what a picture gets faster by, with something left out */
  const without = async (start: () => void, end: () => void, lists = false): Promise<number> => {
    const d: number[] = [], once = async () => { if (lists) await run(); return (await run())[0]; };       // `lists`: something has to be put together anew first, that doesn't count
    let a = await once();
    for (let i = 0; i < ROUNDS; i++) { start(); const x = await once(); end(); const b = await once(); d.push((a + b) / 2 - x); a = b; }
    return two(middle(d));
  };
  const names = Object.keys(VIEWS);
  for (const [i, name] of names.entries()) {
    say(`Measuring how fast this computer draws the city: place ${i + 1} of ${names.length}. Please leave this page open and in front.`);
    await go(VIEWS[name]);
    hold.still = true;
    wrap();
    const whole: number[] = [], own: number[] = [];
    for (let k = 0; k < 14; k++) { const [a, b] = await run(); if (k > 3) { whole.push(a); own.push(b); } }
    const here = new Set(Array.from({ length: scene.getActiveMeshes().length }, (_, k) => kind(scene.getActiveMeshes().data[k]))), parts: Record<string, number[]> = {}, late: Record<string, number> = {};
    for (const [k] of KINDS) if (here.has(k)) parts[k] = [await without(() => { off = k; cut = false; }, () => { off = ""; }), await without(() => { off = k; cut = true; }, () => { off = ""; })];
    late["sun's maps"] = await without(() => { off = "sun's maps"; }, () => { off = ""; });
    const on = post.on as Record<string, boolean>;
    for (const k of Object.keys(on)) if (on[k]) late[k] = await without(() => { on[k] = false; }, () => { on[k] = true; });
    const h = g.houses, share = view.share;
    // the other way round: what it saves that houses' far sides aren't drawn
    late["far sides, saved"] = two(-await without(() => { h.allFaces = true; }, () => { h.allFaces = false; }, true));
    late["fewer pixels"] = await without(() => { post.share = share * 0.75; }, () => { post.share = share; });
    tell("bench", { view: name, size: [engine.getRenderWidth(), engine.getRenderHeight()], share: two(share), whole: two(middle(whole)), own: two(middle(own)), tris: Math.round(scene.getActiveIndices() / 3), parts, late });
    hold.still = false;
  }
  say("Done, thank you. The numbers have been sent; you can close this page.");
}
