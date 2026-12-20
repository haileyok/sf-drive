/** The mixing desk: one bus for each group of sounds, then the master, which never clips. Only the browser's own audio nodes, no script per sample. */

export const db = (v: number): number => 10 ** (v / 20);
export const clamp = (v: number, a: number, b: number): number => (v < a ? a : v > b ? b : v);
/** goes from 0 at a to 1 at b, softly */
export const ease = (v: number, a: number, b: number): number => { const t = clamp((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
export const mix = (a: number, b: number, t: number): number => a + (b - a) * t;

/** A value of an audio node. Told a new one some 18 times a second it glides there; told nearly the same again it doesn't bother the browser. */
export class Knob {
  private was: number;
  constructor(private readonly param: AudioParam, start: number, private readonly soft = 0.05) { this.was = start; param.value = start; }
  to(v: number, now: number, soft = this.soft): void {
    const d = Math.abs(v - this.was);
    if (d === 0 || (d < 0.02 * this.was + 0.0004 && v !== 0)) return;
    this.was = v;
    this.param.setTargetAtTime(v, now, soft);
  }
}

/** Short sounds: a ring of places that are used in turn, so that nothing has to be built but the source itself. */
export class Shots {
  private readonly gains: GainNode[] = [];
  private readonly pans: StereoPannerNode[] = [];
  private next = 0;
  constructor(private readonly ctx: BaseAudioContext, to: AudioNode, places: number) {
    for (let i = 0; i < places; i++) { const g = ctx.createGain(), p = ctx.createStereoPanner(); g.connect(p).connect(to); this.gains.push(g); this.pans.push(p); }
  }
  /** plays a buffer, or `secs` of it from `from` on; returns its gain, with which it can be faded away */
  play(buffer: AudioBuffer, gain: number, rate = 1, pan = 0, wait = 0, from = 0, secs = 0): AudioParam {
    const i = this.next, s = this.ctx.createBufferSource(), at = this.ctx.currentTime + wait;
    this.next = (i + 1) % this.gains.length;
    s.buffer = buffer;
    s.playbackRate.value = rate;
    this.gains[i].gain.value = gain;
    this.pans[i].pan.value = pan;
    s.connect(this.gains[i]);
    if (secs > 0) s.start(at, from, secs); else s.start(at, from);
    return this.gains[i].gain;
  }
}

export class Desk {
  readonly coupe: GainNode; readonly feet: GainNode; /** the steps of others */ readonly others: GainNode; readonly cars: GainNode; readonly town: GainNode;
  /** what goes in here comes back from the walls (room.ts) */
  readonly room: GainNode;
  private readonly master: GainNode;
  /** everything as it leaves: tests listen here */
  readonly out: AudioNode;

  constructor(readonly ctx: BaseAudioContext, open = 1) {
    const g = (v: number, to?: AudioNode) => { const n = ctx.createGain(); n.gain.value = v; if (to) n.connect(to); return n; };
    // the whole mix is held together gently; Chrome adds make-up gain by itself (0.6 of what the curve takes from full scale), which is taken out again
    const glue = ctx.createDynamicsCompressor(), stop = ctx.createDynamicsCompressor(), round = ctx.createWaveShaper();
    glue.threshold.value = -20; glue.knee.value = 14; glue.ratio.value = 2.2; glue.attack.value = 0.015; glue.release.value = 0.28;
    stop.threshold.value = -5; stop.knee.value = 2; stop.ratio.value = 20; stop.attack.value = 0.001; stop.release.value = 0.12;
    // whatever is still too tall is rounded off: straight up to 0.75, never above 0.97
    const n = 2049, curve = new Float32Array(n);
    for (let i = 0; i < n; i++) { const x = (i / (n - 1)) * 2 - 1, a = Math.abs(x); curve[i] = Math.sign(x) * (a < 0.75 ? a : 0.75 + 0.22 * Math.tanh((a - 0.75) / 0.22)); }
    round.curve = curve;
    this.master = g(open);
    this.master.connect(glue).connect(g(db(-5.2))).connect(stop).connect(g(db(-2.6))).connect(round).connect(ctx.destination);
    this.out = round;
    this.room = g(1);
    this.coupe = g(1, this.master); this.feet = g(1, this.master); this.others = g(1, this.master); this.cars = g(1, this.master); this.town = g(1, this.master);
  }

  /** what came back from the walls joins the mix here */
  get returns(): AudioNode { return this.master; }

  /** 0 = silent, 1 = as loud as it is */
  open(v: number, secs = 0.08): void { const t = this.ctx.currentTime; this.master.gain.cancelScheduledValues(t); this.master.gain.setTargetAtTime(v, t, secs); }
}
