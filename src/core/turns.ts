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

/** One step of work that has a picture of its own; at once where no pictures are drawn yet, or whoever waits for it before the first one would wait for ever. */
export function inTurn(work: () => void): void {
  if (performance.now() - asked > 500) work();
  else void inTurns((function* () { work(); })());
}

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
