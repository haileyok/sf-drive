import { view } from "./view";

/**
 * Work that would make one picture late, cut into steps. Every picture does as many of them as fit into its time, one at least (`TilePool.hand`), what was
 * begun first is finished first. Two rows: what stands around first, then the pictures on it, of which there are two gigabytes in the first minute.
 */
interface Job { steps: Generator<void, unknown>; done: (v: never) => void; fail: (e: unknown) => void }
const jobs: Job[] = [], pictures: Job[] = [];
let asked = -1e9;

/** Runs these steps with the next pictures; each `yield` may be the end of a picture's share. `later`: they are for a texture, streets and houses go first. */
export function inTurns<T>(steps: Generator<void, T>, later = false): Promise<T> {
  return new Promise<T>((done, fail) => { (later ? pictures : jobs).push({ steps, done: done as Job["done"], fail }); });
}

/** Whether pictures are drawn already: whoever is waited for before the first one must not wait for a turn. */
export const turning = (): boolean => performance.now() - asked < 500;

/** Megabytes sent to the card since the page was opened (report.ts counts them). */
export const sent = { mb: 0 };
/**
 * What the jobs may send with one picture. A browser keeps some 16 MB on their way to the card; when more come at once the page stands still until the card has fetched
 * them, 40 to 90 ms on a Mac. This much is for a picture that took 14 ms; one that took longer may send more, or a slow machine would wait for its pictures for minutes.
 */
const MB = 1.5;
/** Small steps taken since the last picture (`whenIdle`); whether the jobs have used up what it may send; whether a loading screen hides the pictures. */
let steps = 0, much = false, hidden = true, pace = 1;

let end = 0, from = 0, most = MB;
/** As many steps as fit into what is left of this picture's share, one at least. True when that is used up. */
function run(row: Job[]): boolean {
  while (row.length) {
    const j = row[0];
    try {
      const { done, value } = j.steps.next();
      if (done) { row.shift(); j.done(value as never); }
    } catch (e) { row.shift(); j.fail(e); }
    much = sent.mb - from >= most;
    if (much || performance.now() >= end) return true;
  }
  return false;
}
/** Once per picture. Returns true when there was more to do than it has time for. */
export function takeTurns(ms: number, mb = 0): boolean {
  const was = asked;
  end = (asked = performance.now()) + ms;
  pace = Math.min(3, Math.max(1, (asked - was) / 14));
  from = sent.mb;
  most = mb || MB * pace;
  steps = 0;
  much = false;
  hidden = mb > 100;
  return run(jobs);
}
/** After that, with what is left. */
export const takePictures = (): boolean => run(pictures);

export const turnsLeft = (): number => jobs.length + pictures.length;

/**
 * Turns for small steps that nobody waits for: a quarter of a megabyte to the card and some tenths of a millisecond. They come in what a frame leaves over, a few for each
 * picture, whoever asks for them: idle moments alone are no measure, for while the card is behind there are many of them between two pictures.
 */
export const whenIdle = (): (() => Promise<void>) => idle;
const queue: (() => void)[] = [];
let asking = false, until = 0;
const fast = () => view.speed > 3, share = () => (hidden ? 16 : Math.ceil(pace * (fast() ? 2 : 4) * (much ? 0.5 : 1)));
function idle(): Promise<void> {
  if (!queue.length && steps < share() && performance.now() < until) { steps++; return Promise.resolve(); }
  return new Promise((go) => { queue.push(go); if (!asking) ask(); });
}
function ask(): void {
  asking = true;
  if (typeof requestIdleCallback === "function") requestIdleCallback(serve, { timeout: 16 }); else requestAnimationFrame(serve);
}
/** Whoever waits, one after the other, until this picture's share or its time is used up: a busy page has a single idle moment between two pictures, and often none. */
async function serve(): Promise<void> {
  if (!turning()) steps = 0;                                              // no pictures at all: a page that nobody looks at
  else if (steps >= share()) return void requestAnimationFrame(ask);       // this picture has had its share
  until = performance.now() + (hidden ? 8 : pace * (fast() ? 0.7 : 1.5));      // a tenth of the time, however long the pictures take
  do {
    steps++;
    queue.shift()!();
    for (let i = 0; i < 4; i++) await null;                                // the step is done here, and whoever took it has asked for the next one
  } while (queue.length && steps < share() && performance.now() < until);
  asking = false;
  if (queue.length) ask();
}
