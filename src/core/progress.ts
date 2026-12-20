/** What is being loaded, for the bars on the loading screen (ui/loading.ts). */
export type Stage = "textures" | "streets" | "houses" | "props" | "items" | "shaders";
export interface Count { want: number; have: number }

export const loading: Record<Stage, Count> = {
  textures: { want: 0, have: 0 }, streets: { want: 0, have: 0 }, houses: { want: 0, have: 0 }, props: { want: 0, have: 0 }, items: { want: 0, have: 0 }, shaders: { want: 0, have: 0 },
};
/** Things that went wrong and that whoever looks at the page should know. */
export const troubles: string[] = [];

let bytes = 0;
/** Bytes that came over the network, as sent (packed); the workers report theirs. */
export const received = (): number => bytes;
export const receive = (n: number): void => void (bytes += n);

if (typeof PerformanceObserver !== "undefined")
  new PerformanceObserver((l) => { for (const e of l.getEntries()) bytes += (e as PerformanceResourceTiming).transferSize || 0; }).observe({ type: "resource", buffered: true });

/** Counts something that will be there when `p` is. */
export function track<T>(stage: Stage, p: Promise<T>): Promise<T> {
  loading[stage].want++;
  const done = () => void loading[stage].have++;
  p.then(done, done);
  return p;
}
