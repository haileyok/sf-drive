/**
 * Browsers take the graphics card away from a page now and then: its driver was restarted, memory ran short, the computer woke up. Babylon then makes
 * its own things anew, but whatever was uploaded by hand is gone for good, first of all the ground's pictures: a black floor. So the page starts
 * again by itself, at the same place and the same time of day.
 */
export interface Where { x: number; y: number; z: number; yaw: number; pitch: number; hours: number; paused: boolean; drive: boolean; walk?: boolean }
interface Note { where: Where | null; times: number[] }
const KEY = "sf-again";

const read = (): Note => {
  try { return (JSON.parse(sessionStorage.getItem(KEY) ?? "null") as Note | null) ?? { where: null, times: [] }; } catch { return { where: null, times: [] }; }
};
const write = (n: Note) => { try { sessionStorage.setItem(KEY, JSON.stringify(n)); } catch { /* private window */ } };

/** How often this page has started again in the last ten minutes. */
export const starts = (): number => read().times.filter((t) => Date.now() - t < 600e3).length;

/** Where the visitor was when it happened, as long as `back` hasn't been asked. */
export const again = (): Where | null => read().where;
/** Where the visitor was when it happened, once. */
export function back(): Where | null {
  const n = read(), w = n.where;
  if (w) write({ ...n, where: null });
  return w;
}

/** `where`: called when it happens, null while still loading. `stop`: it keeps happening. */
export function startAgain(canvas: HTMLCanvasElement, where: () => Where | null, say: () => void, stop: () => void): void {
  let done = false;
  canvas.addEventListener("webglcontextlost", () => {
    if (done) return;
    done = true;
    const n = read(), times = [...n.times.filter((t) => Date.now() - t < 600e3), Date.now()];
    write({ where: where() ?? n.where, times });
    if (times.length > 4) return stop();
    say();
    let gone = false;
    const go = () => { if (!gone) { gone = true; location.reload(); } };
    // as soon as the browser has a graphics card to give again
    canvas.addEventListener("webglcontextrestored", () => setTimeout(go, 200));
    setTimeout(go, 8000);
  });
}
