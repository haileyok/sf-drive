/** The search tree over all cells and things that are drawn, away from the page's own thread. */
import { wideTree } from "./tree";
onmessage = (e: MessageEvent<Float32Array<ArrayBuffer>>) => { const t = wideTree(e.data); (postMessage as (m: unknown, t: Transferable[]) => void)(t, [t.nodes.buffer, t.table.buffer]); };
