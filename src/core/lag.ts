/**
 * How far the card is behind. Not every browser tells what a frame costs it, but all of them tell when it has finished one: every tenth frame, how long after our own
 * work that is. More than the time between two frames means that it can't keep up, and then part of what looks like our own work is waiting for room in its line.
 */
const told: number[] = [], last: number[] = [];
let ended = 0, open = 0;

/** To be called when a frame has been drawn. Asks nothing that has to wait for an answer. */
export function frameEnd(gl: WebGL2RenderingContext): void {
  if (++ended % 10 || open > 2 || document.hidden) return;
  const s = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0), t = performance.now();
  if (!s) return;
  open++;
  gl.flush();
  const look = () => {
    const ms = performance.now() - t;
    if (ms < 400 && gl.getSyncParameter(s, gl.SYNC_STATUS) !== gl.SIGNALED) { setTimeout(look, 1); return; }
    open--;
    gl.deleteSync(s);
    last.push(ms);
    if (last.length > 7) last.shift();
    if (told.length < 1000) told.push(ms);
  };
  setTimeout(look, 1);
}

/** In milliseconds, over the last seventy frames. */
export const behind = (): number => [...last].sort((a, b) => a - b)[last.length >> 1] ?? 0;

/** All that has been measured since the last call. */
export const lags = (): number[] => told.splice(0);

/** Frames the card has been given and hasn't finished, the oldest first. */
const line: WebGLSync[] = [];
/** when the last one was finished, whether another waited behind it then, and how long one takes */
let done = 0, kept = false, each = 0, held = 0;
export const hold = { on: !/[?&]nohold\b/.test(location.search), each: () => each, skipped: 0, still: false };

/**
 * Is it time to draw another? A browser takes frame after frame, also from a page whose card can't keep up: on a fast laptop with a fine screen five of them lay in line, every one of
 * them a tenth of a second old when it was seen, and she answered the keys that much late. So a frame is only begun when the card will have finished with those
 * before it by the time ours is ready: it never has to wait for us, and what it shows is as new as can be. `work`: milliseconds our own part takes.
 */
export function room(gl: WebGL2RenderingContext, work: number): boolean {
  if (hold.still) return false;
  if (!hold.on) { if (line.length) { for (const s of line) gl.deleteSync(s); line.length = 0; } return true; }
  const now = performance.now();
  let n = 0;
  while (line.length && gl.getSyncParameter(line[0], gl.SYNC_STATUS) === gl.SIGNALED) { gl.deleteSync(line.shift()!); n++; }
  if (n) {
    if (kept) { const ms = (now - done) / n; if (ms < 200) each += (ms - each) * (each ? 0.08 : 1); }
    done = now; kept = line.length > 0;
  }
  // never for long: a card that doesn't answer is no reason for a picture that stands still
  if (line.length < 2 || now - held > 150) return true;
  if (line.length < 4 && line.length * each - (now - done) < work + 8) return true;
  hold.skipped++;
  return false;
}
/** A frame has been handed over. */
export function given(gl: WebGL2RenderingContext): void {
  held = performance.now();
  if (!hold.on) return;
  if (line.length > 5) { gl.deleteSync(line.shift()!); }
  const s = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
  if (s) line.push(s);
}
