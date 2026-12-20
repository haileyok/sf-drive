import { loading, received, type Stage, troubles } from "../core/progress";

/** name, share of the whole bar, what the step is about */
const STEPS: [Stage, string, number][] = [
  ["textures", "Textures", 0.2], ["streets", "Streets and hills", 0.15], ["houses", "Houses", 0.25], ["props", "Cars, trees, street lights", 0.15], ["items", "Small things", 0.1], ["shaders", "Preparing the graphics card", 0.15],
];
const el = (cls: string, parent: Element, text = "") => {
  const e = document.createElement("div");
  e.className = cls;
  e.textContent = text;
  parent.append(e);
  return e;
};
const mb = (n: number) => `${(n / 1e6).toFixed(n < 1e7 ? 1 : 0)} MB`;

/**
 * The loading screen: one bar for all of it and one per step, with megabytes and seconds, so that waiting and being stuck look different. Once the
 * street is there it goes away, and a small bar in the corner tells what is still being filled in.
 */
export class LoadingScreen {
  private readonly root = document.getElementById("load")!;
  private readonly rows = new Map<Stage, { fill: HTMLElement; count: HTMLElement; row: HTMLElement }>();
  private readonly fill: HTMLElement;
  private readonly line: HTMLElement;
  private readonly note: HTMLElement;
  private readonly chip: HTMLElement;
  private readonly chipFill: HTMLElement;
  private readonly chipText: HTMLElement;
  private readonly t0 = performance.now();
  private readonly timer: number;
  private shown = 0;
  private last = "";
  private changed = performance.now();
  private bytesThen: [number, number][] = [];
  private busySince = 0;
  private chipWant = 0;
  /** what the main program is doing before anything can be counted */
  step = "Starting";
  open = true;

  constructor(private readonly quiet: boolean) {
    this.root.textContent = "";
    const box = el("box", this.root);
    el("title", box, "San Francisco");
    this.fill = el("fill", el("bar big", box));
    this.line = el("line", box);
    for (const [stage, name] of STEPS) {
      const row = el("row", box);
      el("name", row, name);
      const fill = el("fill", el("bar", row));
      this.rows.set(stage, { fill, count: el("count", row), row });
    }
    this.note = el("note", box);
    this.chip = el("chip", document.body);
    this.chipText = el("", this.chip);
    this.chipFill = el("fill", el("bar", this.chip));
    this.timer = window.setInterval(() => this.draw(), 120);
    this.draw();
  }

  /** The street can be seen: out of the way. */
  close(): void {
    if (!this.open) return;
    this.open = false;
    this.root.classList.add("gone"); // lets clicks and drags through at once
  }

  /** Everything from the start: the page is about to load again. */
  reopen(why: string): void {
    this.step = why;
    this.open = true;
    this.root.classList.remove("gone");
    this.draw();
  }

  /** Nothing will come any more. */
  fail(what: string): void {
    this.step = "Stopped";
    troubles.unshift(what);
    this.open = true;
    this.root.classList.remove("gone");
    this.draw();
    clearInterval(this.timer);
  }

  private draw(): void {
    const now = performance.now(), n = received();
    let all = 0, left = 0, want = 0;
    for (const [stage, , share] of STEPS) {
      const c = loading[stage], r = this.rows.get(stage)!;
      const f = c.want ? c.have / c.want : 0;
      if (stage !== "shaders") { left += c.want - c.have; want += c.want; }
      all += share * f;
      if (!this.open) continue;
      r.fill.style.width = `${(f * 100).toFixed(1)}%`;
      r.count.textContent = c.want ? `${c.have} / ${c.want}` : "waiting";
      r.row.classList.toggle("done", c.want > 0 && c.have >= c.want);
    }
    this.shown = Math.max(this.shown, all); // more is asked for along the way: the large bar never runs backwards
    const state = `${left} ${want} ${n} ${loading.shaders.have} ${this.step}`;
    if (state !== this.last) { this.last = state; this.changed = now; }
    if (this.open) {
      this.bytesThen.push([now, n]);
      while (this.bytesThen.length > 2 && now - this.bytesThen[0][0] > 3000) this.bytesThen.shift();
      const [t, b] = this.bytesThen[0], rate = now - t > 500 ? ((n - b) / (now - t)) * 1000 : 0;
      this.fill.style.width = `${(this.shown * 100).toFixed(1)}%`;
      this.line.textContent = `${Math.round(this.shown * 100)} %  ·  ${this.step}  ·  ${mb(n)}${rate > 5e4 ? ` (${mb(rate)}/s)` : ""}  ·  ${Math.round((now - this.t0) / 1000)} s`;
      const still = (now - this.changed) / 1000;
      this.note.textContent = troubles.length ? troubles.slice(0, 3).join("\n")
        : still > 20 ? `Nothing new for ${Math.round(still)} s. The graphics card may still be preparing its programs, which can take a minute the first time.` : "";
      this.note.classList.toggle("bad", troubles.length > 0);
      return;
    }
    // afterwards: a small bar while something nearby is missing, but not for every single piece
    const bad = !this.quiet && troubles.length > 0;
    this.chip.classList.toggle("bad", bad);
    if (bad) {
      this.chip.classList.add("on");
      this.chipText.textContent = `${troubles.length === 1 ? "Something is" : `${troubles.length} things are`} missing. Loading the page again may help.\n${troubles.slice(0, 2).map((t) => t.slice(0, 220)).join("\n")}`;
      this.chipFill.style.width = "100%";
      return;
    }
    if (this.quiet || !left) { this.busySince = 0; this.chip.classList.remove("on"); return; }
    if (!this.busySince) { this.busySince = now; this.chipWant = left; }
    this.chipWant = Math.max(this.chipWant, left);
    if (now - this.busySince < 900) return;
    this.chip.classList.add("on");
    const what = STEPS.filter(([s]) => s !== "shaders" && loading[s].want > loading[s].have).map(([s, name]) => `${name.toLowerCase()} ${loading[s].want - loading[s].have}`);
    this.chipText.textContent = `Filling in: ${what.join(" · ")}`;
    this.chipFill.style.width = `${(100 * (1 - left / this.chipWant)).toFixed(0)}%`;
  }
}
