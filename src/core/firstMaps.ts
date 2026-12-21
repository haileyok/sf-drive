/**
 * What a visit begins with of the maps of the whole city (tools/first_maps.py): exact around the usual start, coarse beyond, two megabytes instead of ten.
 * When the first picture can be seen, the maps themselves come and take over. Whoever begins elsewhere waits for those.
 */
export interface FirstMaps { /** west, south, east and north edge of where it is exact */ box: [number, number, number, number]; parts: Record<string, Uint8Array<ArrayBuffer>> }

/** Where a visit begins that doesn't say where: Alamo Square, before the Painted Ladies. */
export const START = { x: -1560, z: -250, yaw: 80 };
declare global { interface Window { /** this visit begins there (index.html) */ __usual?: boolean } }

let come: Promise<FirstMaps | null> | null = null;
/** Null where there is no such file, or it wouldn't help. */
export const firstMaps = (): Promise<FirstMaps | null> => (come ??= (async () => {
  if (!window.__usual) return null;
  try {
    const r = await fetch("data/first_maps.bin");
    if (!r.ok || /html/.test(r.headers.get("content-type") ?? "")) return null;
    const b = await r.arrayBuffer(), n = new DataView(b).getUint32(0, true), { box, parts } = JSON.parse(new TextDecoder().decode(new Uint8Array(b, 4, n))) as { box: FirstMaps["box"]; parts: Record<string, [number, number]> };
    return { box, parts: Object.fromEntries(Object.entries(parts).map(([k, [from, size]]) => [k, new Uint8Array(b, 4 + n + from, size)])) };
  } catch (e) { console.warn("no first_maps.bin:", e); return null; }
})());

/** The parts some maps are made of, for the worker that unpacks them. */
export function partsOf(m: FirstMaps, ...maps: ("height" | "surface" | "sky")[]): FirstMaps {
  return { box: m.box, parts: Object.fromEntries(Object.entries(m.parts).filter(([k]) => maps.some((n) => k.startsWith(`${n}.`))).map(([k, b]) => [k, b.slice()])) };
}
