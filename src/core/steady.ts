/** Downloads that survive a busy line. Used by the page (net.ts) and by the workers. */

/** Milliseconds before the next try; never the same twice, so that a hundred refused requests don't come back together. */
export const waitFor = (tries: number): number => Math.min(8000, 300 * 2 ** tries) * (0.6 + 0.8 * Math.random());
const TRIES = 9;

/**
 * Makes `fetch` hold at most `most` downloads open and ask again when the server is busy or the line breaks, also in the middle of a file.
 * A tunnel answers 429 above 200 requests at once: without this, a refused file counted as "there is nothing here".
 */
export function steady(most: number, report: (what: string) => void): void {
  const real = globalThis.fetch.bind(globalThis), line: (() => void)[] = [];
  let open = 0;
  const early = (globalThis as { __early?: Map<string, Promise<{ body: ArrayBuffer; headers: Headers } | null> | null> }).__early;
  globalThis.fetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url, head = (init?.method ?? "GET") === "HEAD";
    // asked for already by index.html? In a worker the browser's own store has it
    if (early && !init) {
      const key = new URL(url, location.href).pathname.slice(1), had = await early.get(key);
      if (had) return new Response(had.body, { headers: had.headers });
    }
    for (let n = 0; ; n++) {
      if (open >= most) await new Promise<void>((go) => line.push(go));
      open++;
      let why = "";
      try {
        const r = await real(input, init);
        if (r.status !== 429 && r.status < 500) {
          if (head || !r.ok || r.status === 204) return r;
          return new Response(await r.arrayBuffer(), { status: r.status, headers: r.headers });
        }
        why = `HTTP ${r.status}`;
      } catch (e) {
        if (init?.signal?.aborted) throw e;
        why = (e as Error).message;
      } finally {
        open--;
        line.shift()?.();
      }
      if (n + 1 >= TRIES) {
        report(`${url.replace(/^.*?\/\/[^/]+/, "")} didn't come: ${why}`);
        throw new Error(`${url}: ${why}`);
      }
      await new Promise((go) => setTimeout(go, waitFor(n)));
    }
  };
}
