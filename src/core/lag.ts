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
