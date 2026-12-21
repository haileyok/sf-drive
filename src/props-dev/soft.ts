// The pictures of the props, small at first.
//
// A street needs some hundred and fifty pictures for its trees, cars and poles, fifty megabytes, and a thing is only drawn once all of its pictures are there. So
// all of them stand small in one file (blender/props/soft.py), and every texture begins with its small copy. The large ones come one by one while somebody
// looks around already, the nearest first, and only those that are near enough to be told apart from the small ones.
import type { Scene } from "@babylonjs/core/scene";
import type { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { sharper, texture } from "../core/net";

/** `of`: where a picture begins in the file, how many bytes it has, and the file of the large one if that isn't the picture's own name; `type`: what sort of pictures they are, WebP if it isn't said. */
export interface SoftIndex { file: string; type?: string; of: Record<string, [number, number, string?]> }
/** One picture that still is the small one. `d`: how near something with it stands, m; `told`: somebody says so in every round. */
export interface Soft { t: Texture; from: string; d: number; told: boolean; on: boolean }

const packs = new Map<string, { of: SoftIndex["of"]; type: string; all: Promise<ArrayBuffer> }>();
/** those that wait for their large picture, by address */
const small = new Map<string, Soft>();
let busy = 0;

/** From now on the textures of this folder begin small. */
export function softly(base: string, index: SoftIndex | undefined): void {
  if (!index || packs.has(base) || /[?&]nosoft\b/.test(location.search)) return;
  packs.set(base, { of: index.of, type: index.type ?? "image/webp", all: fetch(base + index.file).then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error(`${index.file}: HTTP ${r.status}`)))) });
}

/** A texture of the folder `base`; `soft` looks after its large picture if it begins small. */
export function soft(base: string, url: string, scene: Scene): Texture {
  const pack = packs.get(base), at = pack?.of[url], name = base + url;
  if (!pack || !at) return texture(name, scene, { invertY: false });
  // without the file the picture itself will do
  const t = texture(name, scene, { invertY: false }, pack.all.then((b) => new Blob([new Uint8Array(b, at[0], at[1])], { type: pack.type }), async () => (await fetch(name)).blob()));
  if (!small.has(name) && !done.has(name)) small.set(name, { t, from: base + (at[2] ?? url), d: TREE.test(url) ? 1e9 : 60, told: TREE.test(url), on: false });
  return t;
}
const done = new Set<string>();
/** Each kind of tree has its own, some megabytes; the rest is shared by many things and always worth having. */
const TREE = /^tex\/(bark|leaves|impostor)_/;

/** Before the distances are told anew; false if no picture waits any more. */
export function toldAnew(): boolean {
  for (const s of small.values()) if (s.told) s.d = 1e9;
  return small.size > 0;
}
/** Something with this picture stands so near. False if it isn't a small one (any more). */
export function near(name: string, d: number): boolean {
  const s = small.get(name);
  if (!s) return false;
  if (!s.told || d < s.d) s.d = d;
  return (s.told = true);
}

/** The next picture to fetch large and how near it is needed. */
export function nextSoft(): Soft | null {
  let best: Soft | null = null;
  for (const s of small.values()) if (!s.on && s.d < (best?.d ?? 1e8)) best = s;
  return best;
}
export function sharpen(s: Soft): Promise<void> {
  s.on = true;
  busy++;
  return sharper(s.t, s.from).catch((e: Error) => console.error(e.message)).then(() => { small.delete(s.t.name); done.add(s.t.name); busy--; });
}
/** Pictures that are on their way. */
export const softBusy = (): number => busy;
