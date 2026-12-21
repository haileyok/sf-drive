import { view } from "./view";

/**
 * Work that would make one picture late, cut into steps. Every picture does as many of them as fit into its time, one at least (`TilePool.hand`), what was
 * begun first is finished first.
 */
interface Job { steps: Generator<void, unknown>; done: (v: never) => void; fail: (e: unknown) => void }
const jobs: Job[] = [];
let asked = -1e9;

/** Runs these steps with the next pictures; each `yield` may be the end of a picture's share. */
export function inTurns<T>(steps: Generator<void, T>): Promise<T> {
  return new Promise<T>((done, fail) => { jobs.push({ steps, done: done as Job["done"], fail }); });
}

/** Whether pictures are drawn already: whoever is waited for before the first one must not wait for a turn. */
export const turning = (): boolean => performance.now() - asked < 500;

/** Once per picture. Returns false when nothing is left to do. */
export function takeTurns(ms: number): boolean {
  const end = (asked = performance.now()) + ms;
  while (jobs.length) {
    const j = jobs[0];
    try {
      const { done, value } = j.steps.next();
      if (done) { jobs.shift(); j.done(value as never); }
    } catch (e) { jobs.shift(); j.fail(e); }
    if (performance.now() >= end) return jobs.length > 0;
  }
  return false;
}

export const turnsLeft = (): number => jobs.length;

/**
 * Turns for steps of some tenths of a millisecond that nobody waits for: in what a frame leaves over, at most four in one; and where frames leave nothing over (a browser
 * that doesn't compile) for one and a half milliseconds of each all the same, half a one while somebody moves fast: ground and items together are 5,000 steps.
 */
export function whenIdle(): () => Promise<void> {
  let left: IdleDeadline | null = null, had = 0, t0 = 0;
  return async () => {
    const spent = performance.now() - t0, quick = view.speed > 3;
    if (left && (spent < (quick ? 0.5 : 1.5) || (!quick && ++had < 4 && left.timeRemaining() > 3))) return;
    left = await new Promise<IdleDeadline | null>((go) => (typeof requestIdleCallback === "function" ? requestIdleCallback(go, { timeout: 16 }) : requestAnimationFrame(() => go(null))));
    had = 0; t0 = performance.now();
  };
}
