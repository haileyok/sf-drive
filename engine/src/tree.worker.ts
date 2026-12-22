/** The search tree over all cells and things that are drawn, away from the page's own thread. */
import { treeOfInstances } from "./tree";
onmessage = (e: MessageEvent<Float32Array<ArrayBuffer>>) => { const t = treeOfInstances(e.data) as Float32Array<ArrayBuffer>; (postMessage as (m: unknown, t: Transferable[]) => void)(t, [t.buffer]); };
