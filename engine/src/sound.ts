/**
 * The city's sound, all of it made here with WebAudio: no recordings and no files. The coupe's flat six (on and off load, revs, shifts, crackle on the
 * overrun), its tyres (rolling, singing at the limit, hissing when wet), wind, kerb thumps, scrapes and knocks, its horn; the traffic near by (the
 * nearest 8 cars and a bus) placed where they are, fading with distance and pitched by Doppler, the bus's brakes and air, a horn now and then; the
 * crossings' locator ticks and their fast ticking at walk; the wind; gulls and a far fog horn when it is misty; murmur and music from the bars at night.
 *   const sound = new Sound(); sound.on = true;     // it starts at the first key or click (Chrome lets a page make sound only after one)
 *   each frame: sound.step(dt, eye, yaw, coupe, road, env);
 * Scene coordinates (x east, y up, z north), yaw in degrees clockwise from north. The voices are built once, at the first gesture; step() only moves
 * their knobs and allocates nothing.
 */
import type { Drive } from "./drive";
import type { road as roadState } from "./road";
import type { Made } from "./sound.worker";

type Road = typeof roadState;
/** What the page knows of the weather, the hour and the street furniture that sounds. */
export interface SoundEnv {
  /** hours, 0 to 24 */
  hour: number;
  /** how misty, 0 to 1 (gulls and the fog horn from 0.3) */
  mist: number;
  /** how wet the streets are, 0 to 1 */
  rain: number;
  /** wind at street level, m/s */
  wind: number;
  /** pedestrian signals: x, z, walk (1 while the walking figure is lit, else 0), three numbers each */
  crossings?: { at: Float32Array; count: number };
  /** her steps: how hard a foot came down in this frame (0: none, 0.3 a walk, 1 a run) */
  foot?: number;
  /** bars and cafes: x, z, how loud (0 to 1), three numbers each; heard in the evening and at night */
  bars?: { at: Float32Array; count: number };
}

const C = 343, TAU = Math.PI * 2;
const VOICES = 8, CROSSINGS = 4, BARS = 2, GULLS = 2;

// ------------------------------------------------------------------------------------------------ the voices

/** a repeatable random number generator */
function rng(seed: number): () => number {
  let s = seed >>> 0 || 1;
  return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
}
const smooth = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

interface Traffic { eng: AudioBufferSourceNode; engGain: GainNode; tyre: AudioBufferSourceNode; tyreLow: BiquadFilterNode; tyreGain: GainNode; out: GainNode; pan: PannerNode; car: number; x: number; z: number; v: number }

export class Sound {
  private _on = false;
  private ctx: AudioContext | null = null;
  private master!: GainNode;
  private room!: ConvolverNode;
  private t0 = 0;
  private random = rng(9);
  // the coupe
  private revsOn: AudioBufferSourceNode[] = []; private revsOff: AudioBufferSourceNode[] = []; private gainOn: GainNode[] = []; private gainOff: GainNode[] = [];
  private revs: number[] = []; private muffle!: BiquadFilterNode; private world!: GainNode; private worldLow!: BiquadFilterNode;
  private tone!: BiquadFilterNode; private carBus!: GainNode; private inside!: BiquadFilterNode; private body!: BiquadFilterNode; private enginePan!: PannerNode; private carPan!: PannerNode; private engineLevel!: GainNode;
  private intake!: BiquadFilterNode; private intakeGain!: GainNode; private whine!: OscillatorNode; private whineGain!: GainNode;
  private crack!: GainNode; private clunk!: GainNode;
  private roll!: BiquadFilterNode; private rollGain!: GainNode; private sq1!: BiquadFilterNode; private sq2!: BiquadFilterNode; private squeal!: GainNode; private hiss!: GainNode;
  private wind!: BiquadFilterNode; private windGain!: GainNode; private thump!: GainNode; private scrape!: GainNode; private heel!: GainNode; private sole!: GainNode; private soleTone!: BiquadFilterNode; private knock!: GainNode;
  private horn!: GainNode; private hornPan!: PannerNode;
  // the traffic
  private voices: Traffic[] = []; private bus!: Traffic; private busWhine!: OscillatorNode; private busWhineGain!: GainNode; private busSqueal!: GainNode; private busAir!: GainNode;
  private honk!: GainNode; private honkPan!: PannerNode;
  // the street
  private ticks: { slow: GainNode; fast: GainNode; pan: PannerNode }[] = [];
  private bars: { talk: GainNode; tune: GainNode; pan: PannerNode }[] = [];
  private gulls: { osc: OscillatorNode; gain: GainNode; pan: PannerNode; next: number }[] = []; private gullCurve = new Float32Array(24);
  private fog!: OscillatorNode; private fog2!: OscillatorNode; private fogGain!: GainNode; private fogPan!: PannerNode; private fogNext = 0;
  private gust!: BiquadFilterNode; private gustGain!: GainNode; private whistle!: GainNode;
  // what step() keeps from one frame to the next
  private lastGear = 1; private lastThrottle = 0; private readonly lastTravel = new Float64Array(4); private readonly thumpWait = new Float64Array(4); private hornWas = false;
  private ex = 0; private ez = 0; private evx = 0; private evz = 0; private started = false; private gestured = false; private sleep = 0; private busV = 0; private busX = 1e9; private busZ = 1e9; private honkWait = 5;
  private readonly dist = new Float32Array(128); private readonly pick = new Int16Array(VOICES); private readonly taken = new Uint8Array(128);
  private readonly near = new Int16Array(Math.max(CROSSINGS, BARS)); private readonly nearD = new Float32Array(Math.max(CROSSINGS, BARS));

  constructor() {
    if (typeof window !== "undefined") { window.addEventListener("keydown", this.wake, true); window.addEventListener("pointerdown", this.wake, true); }
    for (let i = 0; i < this.gullCurve.length; i++) { const t = i / (this.gullCurve.length - 1); this.gullCurve[i] = 1350 + 1100 * Math.sin(Math.PI * Math.min(1, t * 1.6)) * (1 - 0.35 * t); }
  }

  get on(): boolean { return this._on; }
  /** on: it starts (or, before the first key or click, waits for it); off: it fades and the audio stops working altogether */
  set on(v: boolean) {
    this._on = v;
    if (v && (this.gestured || (typeof navigator !== "undefined" && navigator.userActivation?.hasBeenActive))) this.start();
    const c = this.ctx;
    if (!c || !this.started) return;
    this.master.gain.setTargetAtTime(v ? 0.8 : 0, c.currentTime, 0.08);
    window.clearTimeout(this.sleep);
    if (!v) this.sleep = window.setTimeout(() => { if (!this._on) void c.suspend(); }, 600);
  }

  /** a key or a click: from now on the page may make sound */
  private readonly wake = (): void => {
    this.gestured = true;
    if (this._on) this.start();
  };

  /** the context, and the sounds made away from the page's thread; the voices are built when they come */
  private start(): void {
    if (!this.ctx) {
      const c = new AudioContext({ latencyHint: "interactive" });
      this.ctx = c; this.t0 = c.currentTime;
      const w = new Worker(new URL("./sound.worker.ts", import.meta.url), { type: "module" });
      w.onmessage = (e: MessageEvent<Made>) => { w.terminate(); this.build(e.data); if (this._on) this.master.gain.setTargetAtTime(0.8, c.currentTime, 0.3); else void c.suspend(); };
      w.postMessage(c.sampleRate);
    }
    if (this.ctx.state !== "running") void this.ctx.resume();
  }

  private build(m: Made): void {
    const c = this.ctx!, SR = c.sampleRate;
    const buf = (x: Float32Array, y?: Float32Array) => { const b = c.createBuffer(y ? 2 : 1, x.length, SR); b.copyToChannel(x as Float32Array<ArrayBuffer>, 0); if (y) b.copyToChannel(y as Float32Array<ArrayBuffer>, 1); return b; };
    const loop = (b: AudioBuffer, rate = 1, at = 0) => { const s = c.createBufferSource(); s.buffer = b; s.loop = true; s.playbackRate.value = rate; s.start(c.currentTime, at % b.duration); return s; };
    const gain = (v = 0) => { const g = c.createGain(); g.gain.value = v; return g; };
    const filter = (type: BiquadFilterType, f: number, q = 0.7) => { const b = c.createBiquadFilter(); b.type = type; b.frequency.value = f; b.Q.value = q; return b; };
    // HRTF (heard round the head) only where it matters: the traffic going by and the coupe's engine; the rest is panned left and right
    const panner = (ref = 4, roll = 1, hrtf = false) => { const p = c.createPanner(); p.panningModel = hrtf ? "HRTF" : "equalpower"; p.distanceModel = "inverse"; p.refDistance = ref; p.rolloffFactor = roll; p.maxDistance = 10000; return p; };
    const chain = (...n: AudioNode[]) => { for (let i = 1; i < n.length; i++) n[i - 1].connect(n[i]); return n[n.length - 1]; };

    this.master = gain(0);
    const comp = c.createDynamicsCompressor(); comp.threshold.value = -16; comp.ratio.value = 4; comp.attack.value = 0.005; comp.release.value = 0.2;
    chain(this.master, comp, c.destination);
    // everything outside the coupe, muffled while one sits in it
    this.world = gain(1); this.worldLow = filter("lowpass", 20000); chain(this.world, this.worldLow, this.master);
    this.room = c.createConvolver(); this.room.buffer = buf(m.echoL, m.echoR);
    const wet = gain(0.5); chain(this.room, wet, this.world);
    const hiss = buf(m.hiss), hiss2 = buf(m.hiss2);

    // ---- the coupe: its engine behind the seats, its tyres, wind and knocks round the middle
    this.inside = filter("lowpass", 18000); this.body = filter("peaking", 110, 0.8);
    this.enginePan = panner(3, 1, true); this.carPan = panner(3, 1);
    this.carBus = gain(0);
    chain(this.carBus, this.inside, this.body, this.carPan, this.master);
    const engineBus = gain(1); this.engineLevel = gain(0); this.tone = filter("lowpass", 3000, 0.6);
    chain(engineBus, this.tone, this.engineLevel);
    this.muffle = filter("lowpass", 18000); chain(this.engineLevel, this.muffle, this.enginePan, this.master);
    this.engineLevel.connect(this.room);
    this.revs = m.revs;
    for (let i = 0; i < m.revs.length; i++) {
      const gOn = gain(0), gOff = gain(0), sOn = loop(buf(m.on[i])), sOff = loop(buf(m.off[i]));
      sOn.connect(gOn); sOff.connect(gOff); gOn.connect(engineBus); gOff.connect(engineBus);
      this.revsOn.push(sOn); this.revsOff.push(sOff); this.gainOn.push(gOn); this.gainOff.push(gOff);
    }
    this.intake = filter("bandpass", 400, 1.2); this.intakeGain = gain(0); chain(loop(hiss, 1, 0.3), this.intake, this.intakeGain, this.engineLevel);
    this.whine = c.createOscillator(); this.whine.type = "sine"; this.whineGain = gain(0); chain(this.whine, this.whineGain, this.engineLevel); this.whine.start();
    this.crack = gain(0); chain(loop(buf(m.crackle)), this.crack, this.muffle);
    this.clunk = gain(0); chain(loop(hiss, 1, 1.1), filter("bandpass", 1900, 2.5), this.clunk, this.carBus);
    this.roll = filter("lowpass", 300); this.rollGain = gain(0); chain(loop(hiss2), this.roll, this.rollGain, this.carBus);
    const sq = loop(hiss, 1, 0.7); this.sq1 = filter("bandpass", 800, 14); this.sq2 = filter("bandpass", 1500, 11); this.squeal = gain(0);
    sq.connect(this.sq1); sq.connect(this.sq2); this.sq1.connect(this.squeal); this.sq2.connect(this.squeal); this.squeal.connect(this.carBus);
    this.hiss = gain(0); chain(loop(hiss2, 1, 1.4), filter("highpass", 2600), filter("peaking", 5500, 1), this.hiss, this.carBus);
    this.wind = filter("bandpass", 600, 0.8); this.windGain = gain(0); chain(loop(hiss, 1, 1.7), this.wind, this.windGain, this.carBus);
    const low = c.createOscillator(); low.frequency.value = 62; low.start();
    this.thump = gain(0); low.connect(this.thump); chain(loop(hiss2, 1, 0.2), filter("lowpass", 350), this.thump); this.thump.connect(this.carBus);
    // her shoes on concrete: a dull knock of the heel, then the sole's grit; behind them the street's echo
    this.heel = gain(0); chain(loop(hiss2, 0.8, 0.9), filter("lowpass", 260, 1.1), this.heel, this.world); this.sole = gain(0); this.soleTone = filter("bandpass", 2600, 0.7); chain(loop(hiss, 1, 2.3), this.soleTone, this.sole, this.world); this.sole.connect(this.room); this.heel.connect(this.room);
    this.scrape = gain(0); chain(loop(hiss, 0.9, 0.5), filter("bandpass", 2700, 1.6), this.scrape, this.carBus);
    this.knock = gain(0); low.connect(this.knock); chain(loop(hiss2, 0.7, 2.1), filter("lowpass", 1800), this.knock); this.knock.connect(this.carBus);
    // its horn: two notes, a major third apart
    this.horn = gain(0); this.hornPan = panner(3, 1);
    const hornTone = filter("lowpass", 2600, 1);
    for (const f of [415, 523]) { const o = c.createOscillator(); o.type = "square"; o.frequency.value = f; o.connect(hornTone); o.start(); }
    chain(hornTone, this.horn, this.hornPan, this.master); this.horn.connect(this.room);

    // ---- the traffic: a four-cylinder hum and tyres each, and the bus
    const car = buf(m.car), diesel = buf(m.diesel);
    const voice = (b: AudioBuffer, k: number): Traffic => {
      const eng = loop(b, 1, k * 0.13), engGain = gain(0), tyre = loop(hiss2, 1, k * 0.37), tyreLow = filter("lowpass", 400), tyreGain = gain(0), out = gain(0), pan = panner(4, 1.1, true);
      chain(eng, filter("lowpass", 1400), engGain, out); chain(tyre, tyreLow, tyreGain, out); chain(out, pan, this.world);
      return { eng, engGain, tyre, tyreLow, tyreGain, out, pan, car: -1, x: 1e9, z: 1e9, v: 0 };
    };
    for (let k = 0; k < VOICES; k++) this.voices.push(voice(car, k));
    this.bus = voice(diesel, 9);
    this.busWhine = c.createOscillator(); this.busWhine.type = "triangle"; this.busWhineGain = gain(0); chain(this.busWhine, this.busWhineGain, this.bus.out); this.busWhine.start();
    this.busSqueal = gain(0); chain(loop(hiss, 1, 0.9), filter("bandpass", 2950, 28), this.busSqueal, this.bus.out);
    this.busAir = gain(0); chain(loop(hiss2, 1, 2.6), filter("highpass", 2800), this.busAir, this.bus.out);
    this.honk = gain(0); this.honkPan = panner(4, 1);
    const honkTone = filter("lowpass", 2200, 1);
    for (const f of [370, 466]) { const o = c.createOscillator(); o.type = "sawtooth"; o.frequency.value = f; o.connect(honkTone); o.start(); }
    chain(honkTone, this.honk, this.honkPan, this.world); this.honk.connect(this.room);

    // ---- the street
    const slow = buf(m.slow), fast = buf(m.fast);
    for (let k = 0; k < CROSSINGS; k++) {
      const s = gain(0), f = gain(0), pan = panner(2, 1.3);
      chain(loop(slow, 1, k * 0.21), s, pan); chain(loop(fast, 1, k * 0.03), f, pan); pan.connect(this.world);
      this.ticks.push({ slow: s, fast: f, pan });
    }
    const talk = buf(m.babble), tune = buf(m.music);
    for (let k = 0; k < BARS; k++) {
      const t = gain(0), u = gain(0), pan = panner(5, 1.2);
      chain(loop(talk, 1, k * 2.3), filter("bandpass", 1100, 0.6), t, pan); chain(loop(tune, 1, k * 2.7), filter("lowpass", 1600), u, pan); pan.connect(this.world);
      this.bars.push({ talk: t, tune: u, pan });
    }
    for (let k = 0; k < GULLS; k++) {
      const osc = c.createOscillator(); osc.type = "sawtooth"; const g = gain(0), pan = panner(10, 1);
      chain(osc, filter("bandpass", 2100, 2.5), g, pan, this.world); g.connect(this.room); osc.start();
      this.gulls.push({ osc, gain: g, pan, next: 3 + k * 5 });
    }
    // the fog horns at the Gate, far off: two notes, mostly echo
    this.fog = c.createOscillator(); this.fog.type = "sawtooth"; this.fog2 = c.createOscillator(); this.fog2.type = "sawtooth";
    this.fogGain = gain(0); this.fogPan = panner(1, 0);
    const fogTone = filter("lowpass", 340, 1.2); this.fog.connect(fogTone); this.fog2.connect(fogTone); this.fog.start(); this.fog2.start();
    this.fog.frequency.value = 176; this.fog2.frequency.value = 88;
    const fogDry = gain(0.25); chain(fogTone, this.fogGain, fogDry, this.fogPan, this.world); this.fogGain.connect(this.room);
    this.fogNext = 6;
    // wind in the street and a whistle round corners
    this.gust = filter("lowpass", 400); this.gustGain = gain(0); chain(loop(hiss2, 0.8, 0.9), this.gust, this.gustGain, this.world);
    this.whistle = gain(0); chain(loop(hiss, 1, 2.2), filter("bandpass", 1250, 9), this.whistle, this.world);
    this.started = true;
  }

  /** One frame: dt seconds, the camera's eye and yaw (degrees), the coupe (or null when there is none), what the traffic shares, the weather and hour. */
  step(dt: number, eye: ArrayLike<number>, yaw: number, coupe: Drive | null, road: Road, env: SoundEnv): void {
    const c = this.ctx;
    if (!c || !this.started || !this._on || c.state !== "running" || !(dt > 0)) return;
    const t = c.currentTime, now = t - this.t0, L = c.listener, h = (yaw * Math.PI) / 180, fx = Math.sin(h), fz = Math.cos(h);
    // the listener (WebAudio's z is the scene's -z)
    const lvx = (eye[0] - this.ex) / dt, lvz = (eye[2] - this.ez) / dt, k = Math.min(1, dt * 6);
    this.evx += ((Number.isFinite(lvx) && Math.abs(lvx) < 80 ? lvx : 0) - this.evx) * k; this.evz += ((Number.isFinite(lvz) && Math.abs(lvz) < 80 ? lvz : 0) - this.evz) * k;
    this.ex = eye[0]; this.ez = eye[2];
    if (L.positionX) {
      L.positionX.value = eye[0]; L.positionY.value = eye[1]; L.positionZ.value = -eye[2];
      L.forwardX.value = fx; L.forwardY.value = 0; L.forwardZ.value = -fz; L.upX.value = 0; L.upY.value = 1; L.upZ.value = 0;
    }
    if (env.foot) {      // no two steps alike
      const f = env.foot * (0.8 + Math.random() * 0.4), H = this.heel.gain, S = this.sole.gain, late = 0.045 - 0.025 * env.foot; H.cancelScheduledValues(t); H.setValueAtTime(0.9 * f, t); H.setTargetAtTime(0, t + 0.004, 0.018);
      this.soleTone.frequency.setValueAtTime(2000 + Math.random() * 1600, t); S.cancelScheduledValues(t); S.setValueAtTime(0.05 * f, t); S.linearRampToValueAtTime(0.13 * f, t + late); S.setTargetAtTime(0, t + late, 0.03 + Math.random() * 0.015);
    }
    this.car(t, dt, eye, coupe, road, env);
    this.traffic(t, dt, eye, road, env);
    this.street(t, now, dt, eye, env);
  }

  private place(p: PannerNode, t: number, x: number, y: number, z: number, k = 0.03): void {
    p.positionX.setTargetAtTime(x, t, k); p.positionY.setTargetAtTime(y, t, k); p.positionZ.setTargetAtTime(-z, t, k);
  }
  private to(g: AudioParam, v: number, t: number, k: number): void { g.setTargetAtTime(v, t, k); }

  // ------------------------------------------------------------------------------------------------ the coupe
  private car(t: number, dt: number, eye: ArrayLike<number>, d: Drive | null, road: Road, env: SoundEnv): void {
    if (!d || !road.me.on) {
      this.to(this.carBus.gain, 0, t, 0.2); this.to(this.engineLevel.gain, 0, t, 0.2); this.to(this.horn.gain, 0, t, 0.05); this.hornWas = false;
      this.to(this.worldLow.frequency, 20000, t, 0.1); this.to(this.world.gain, 1, t, 0.1);
      return;
    }
    const p = d.pose, sp = Math.abs(p.speed), hx = Math.sin(p.yaw), hz = Math.cos(p.yaw), rpm = Math.max(500, d.rpm);
    // inside: the eye within the cabin; the engine sits behind the seats
    const ix = eye[0] - p.x, iz = eye[2] - p.z, inCab = ix * ix + iz * iz < 1.6 * 1.6 && Math.abs(eye[1] - p.y) < 1.6;
    this.place(this.carPan, t, p.x, p.y + 0.5, p.z, 0.01);
    this.place(this.enginePan, t, p.x - hx * 1.75, p.y + 0.45, p.z - hz * 1.75, 0.01);
    this.place(this.hornPan, t, p.x + hx * 2.0, p.y + 0.5, p.z + hz * 2.0, 0.01);
    this.to(this.inside.frequency, inCab ? 2600 : 18000, t, 0.05);
    this.to(this.body.gain, inCab ? 5 : 0, t, 0.05);
    this.to(this.muffle.frequency, inCab ? 3800 : 18000, t, 0.05);
    this.to(this.worldLow.frequency, inCab ? 1500 : 20000, t, 0.05); this.to(this.world.gain, inCab ? 0.55 : 1, t, 0.05);
    this.to(this.carBus.gain, 1, t, 0.1);
    // the engine: the two buffers nearest these revs, on and off load
    const load = Math.max(0, Math.min(1, d.throttle)) * (d.shifting > 0 ? 0.15 : 1);
    const R = this.revs;
    let i = 0;
    while (i < R.length - 2 && rpm > R[i + 1]) i++;
    const w = Math.max(0, Math.min(1, Math.log(rpm / R[i]) / Math.log(R[i + 1] / R[i]))), a = Math.cos((w * Math.PI) / 2), b = Math.sin((w * Math.PI) / 2);
    const onG = 0.3 + 0.7 * load, offG = 0.85 - 0.6 * load;
    for (let j = 0; j < R.length; j++) {
      const share = j === i ? a : j === i + 1 ? b : 0, rate = Math.max(0.3, Math.min(3.5, rpm / R[j]));
      this.revsOn[j].playbackRate.setTargetAtTime(rate, t, 0.012); this.revsOff[j].playbackRate.setTargetAtTime(rate, t, 0.012);
      this.to(this.gainOn[j].gain, share * onG, t, 0.025); this.to(this.gainOff[j].gain, share * offG, t, 0.04);
    }
    const r = rpm / 8400;
    this.to(this.engineLevel.gain, (0.32 + 0.6 * r ** 0.8) * (0.75 + 0.35 * load), t, 0.03);
    this.to(this.tone.frequency, 900 + 5200 * load * (0.4 + r) + 1400 * r, t, 0.03);
    this.to(this.intake.frequency, Math.min(3000, (rpm / 60) * 6), t, 0.02);
    this.to(this.intakeGain.gain, 0.22 * load * r, t, 0.03);
    this.whine.frequency.setTargetAtTime((rpm / 60) * 2.9, t, 0.02);
    this.to(this.whineGain.gain, 0.006 + 0.018 * r, t, 0.05);
    // a shift: a clunk; quick off the throttle up high: pops
    if (d.gear !== this.lastGear) {
      this.clunk.gain.cancelScheduledValues(t); this.clunk.gain.setValueAtTime(0.9, t); this.clunk.gain.setTargetAtTime(0, t + 0.012, 0.018);
      if (d.gear > this.lastGear && rpm > 5200) { this.crack.gain.cancelScheduledValues(t); this.crack.gain.setValueAtTime(0.9, t); this.crack.gain.setTargetAtTime(0, t + 0.05, 0.08); }
      this.lastGear = d.gear;
    }
    if (this.lastThrottle > 0.55 && d.throttle < 0.12 && rpm > 4200) { this.crack.gain.cancelScheduledValues(t); this.crack.gain.setValueAtTime(1, t); this.crack.gain.setTargetAtTime(0, t + 0.1, 0.25); }
    this.lastThrottle = d.throttle;
    // tyres: rolling, singing when they slip, hissing on a wet street
    let slip = 0;
    for (let j = 0; j < 4; j++) slip = Math.max(slip, smooth(0.05, 0.2, Math.abs(d.slipY[j])), smooth(0.1, 0.45, Math.abs(d.slipX[j])));
    slip *= Math.min(1, sp / 3);
    const jitter = Math.sin(t * 23.7) * 0.5 + Math.sin(t * 37.1) * 0.5;
    this.to(this.squeal.gain, 2.4 * slip, t, 0.03);
    this.to(this.sq1.frequency, 760 + 320 * slip + 40 * jitter, t, 0.02); this.to(this.sq2.frequency, 1420 + 520 * slip - 50 * jitter, t, 0.02);
    this.to(this.rollGain.gain, 0.2 * Math.min(1, (sp / 32) ** 1.2), t, 0.05);
    this.to(this.roll.frequency, 220 + 28 * sp + 900 * env.rain, t, 0.05);
    this.to(this.hiss.gain, 0.26 * env.rain * Math.min(1, sp / 12), t, 0.05);
    this.to(this.windGain.gain, (inCab ? 0.12 : 0.3) * Math.min(1, (sp / 45) ** 2), t, 0.08);
    this.to(this.wind.frequency, 450 + 22 * sp, t, 0.08);
    // kerbs: a wheel pushed up fast
    let bump = 0;
    for (let j = 0; j < 4; j++) {
      const v = (d.travel[j] - this.lastTravel[j]) / dt;
      this.lastTravel[j] = d.travel[j];
      this.thumpWait[j] -= dt;
      if (v > 0.45 && this.thumpWait[j] <= 0) { bump = Math.max(bump, Math.min(1, v / 1.8)); this.thumpWait[j] = 0.15; }
    }
    if (bump > 0) { this.thump.gain.cancelScheduledValues(t); this.thump.gain.setValueAtTime(0.7 * bump, t); this.thump.gain.setTargetAtTime(0, t + 0.01, 0.05); }
    // what it hits: a knock (also a light thing knocked aside), or a scrape while it slides along
    const hit = Math.max(d.crash, d.knock);
    if (hit > 1.5) { this.knock.gain.cancelScheduledValues(t); this.knock.gain.setValueAtTime(Math.min(0.7, hit / 8), t); this.knock.gain.setTargetAtTime(0, t + 0.02, 0.12); }
    this.to(this.scrape.gain, hit > 0.15 && hit <= 1.5 ? 0.15 + 0.3 * (hit / 1.5) : 0, t, hit > 0.15 ? 0.01 : 0.08);
    // the horn
    const horn = road.me.horn;
    if (horn !== this.hornWas) { this.to(this.horn.gain, horn ? 0.3 : 0, t, horn ? 0.008 : 0.03); this.hornWas = horn; }
  }

  // ------------------------------------------------------------------------------------------------ the traffic
  private traffic(t: number, dt: number, eye: ArrayLike<number>, road: Road, env: SoundEnv): void {
    const n = Math.min(road.count, 128), C8 = road.cars, D = this.dist, ex = eye[0], ez = eye[2];
    let bus = -1, busD = 1e9;
    for (let i = 0; i < n; i++) {
      const dx = C8[i * 8] - ex, dz = C8[i * 8 + 1] - ez;
      D[i] = dx * dx + dz * dz; this.taken[i] = 0;
      if (C8[i * 8 + 2] > 4.2 && D[i] < busD) { bus = i; busD = D[i]; }
    }
    if (bus >= 0) this.taken[bus] = 1;
    // the nearest cars, then each voice keeps its car if it is still among them
    let picked = 0;
    for (let k = 0; k < VOICES; k++) {
      let best = -1;
      for (let i = 0; i < n; i++) if (!this.taken[i] && D[i] < 90 * 90 && (best < 0 || D[i] < D[best])) best = i;
      if (best < 0) break;
      this.taken[best] = 2; this.pick[picked++] = best;
    }
    for (let v = 0; v < VOICES; v++) {
      const o = this.voices[v];
      o.car = -1;
      for (let k = 0; k < picked; k++) {
        const i = this.pick[k];
        if (i < 0) continue;
        const dx = C8[i * 8] - o.x, dz = C8[i * 8 + 1] - o.z;
        if (dx * dx + dz * dz < 16) { o.car = i; this.pick[k] = -1; break; }
      }
    }
    for (let v = 0; v < VOICES; v++) {
      const o = this.voices[v];
      if (o.car >= 0) continue;
      for (let k = 0; k < picked; k++) if (this.pick[k] >= 0) { o.car = this.pick[k]; this.pick[k] = -1; o.x = C8[o.car * 8]; o.z = C8[o.car * 8 + 1]; break; }
    }
    for (let v = 0; v < VOICES; v++) this.drive(this.voices[v], t, dt, ex, ez, C8, env, false);
    // the bus, its whine, brakes and air
    const B = this.bus;
    if (bus >= 0) {
      const x = C8[bus * 8], z = C8[bus * 8 + 1], same = (x - this.busX) ** 2 + (z - this.busZ) ** 2 < 9, v = Math.hypot(C8[bus * 8 + 6], C8[bus * 8 + 7]);
      const slowing = same ? (this.busV - v) / dt : 0;
      B.car = bus; this.drive(B, t, dt, ex, ez, C8, env, true);
      this.busWhine.frequency.setTargetAtTime(240 + v * 70, t, 0.1);
      this.to(this.busWhineGain.gain, 0.05 * Math.min(1, v / 4), t, 0.1);
      this.to(this.busSqueal.gain, same && v > 1.5 && v < 7 && slowing > 0.6 ? 1.6 : 0, t, 0.08);
      if (same && this.busV > 0.5 && v < 0.15) { this.busAir.gain.cancelScheduledValues(t); this.busAir.gain.setValueAtTime(0.35, t); this.busAir.gain.setTargetAtTime(0, t + 0.3, 0.35); }
      this.busV = v; this.busX = x; this.busZ = z;
    } else { B.car = -1; this.drive(B, t, dt, ex, ez, C8, env, true); this.busX = 1e9; }
    // now and then a horn from a car that stands right behind the coupe
    this.honkWait -= dt;
    if (this.honkWait <= 0 && road.me.on) {
      this.honkWait = 2;
      for (let i = 0; i < n; i++) {
        const o = i * 8, dx = road.me.x - C8[o], dz = road.me.z - C8[o + 1], ahead = dx * C8[o + 5] + dz * C8[o + 4];
        if (Math.hypot(C8[o + 6], C8[o + 7]) < 0.3 && road.me.v < 0.3 && ahead > 3 && ahead < 10 && dx * dx + dz * dz < 121 && this.random() < 0.25) {
          this.place(this.honkPan, t, C8[o], 1, C8[o + 1], 0.001);
          const g = this.honk.gain; g.cancelScheduledValues(t); g.setValueAtTime(0, t); g.linearRampToValueAtTime(0.3, t + 0.01); g.setValueAtTime(0.3, t + 0.18); g.linearRampToValueAtTime(0, t + 0.21);
          if (this.random() < 0.5) { g.linearRampToValueAtTime(0.3, t + 0.32); g.setValueAtTime(0.3, t + 0.6); g.linearRampToValueAtTime(0, t + 0.64); }
          this.honkWait = 6 + this.random() * 10;
          break;
        }
      }
    }
  }

  /** one car's voice where its car is, Doppler from how fast the two come together */
  private drive(o: Traffic, t: number, dt: number, ex: number, ez: number, C8: Float32Array, env: SoundEnv, bus: boolean): void {
    if (o.car < 0) { this.to(o.out.gain, 0, t, 0.15); return; }
    const i = o.car * 8, x = C8[i], z = C8[i + 1], vx = C8[i + 6], vz = C8[i + 7], v = Math.hypot(vx, vz), d = Math.hypot(x - ex, z - ez) || 1;
    const toward = ((vx - this.evx) * (x - ex) + (vz - this.evz) * (z - ez)) / d, doppler = Math.max(0.7, Math.min(1.4, C / (C + toward)));
    o.x = x; o.z = z;
    this.place(o.pan, t, x, bus ? 1.2 : 0.6, z, 0.02);
    const accel = Math.max(-1, Math.min(1, (v - o.v) / Math.max(dt, 1e-3) / 2.5));
    o.v = v;
    // revs: up in each gear as it gathers speed, down at a shift
    const gearSpan = bus ? 9 : 7, inGear = (v % gearSpan) / gearSpan, rpm = (bus ? 650 : 800) + (bus ? 500 : 1800) * inGear * Math.min(1, v / 3) + (bus ? 0 : v * 25);
    o.eng.playbackRate.setTargetAtTime((rpm / (bus ? 700 : 1000)) * doppler, t, 0.05);
    o.tyre.playbackRate.setTargetAtTime(doppler, t, 0.05);
    this.to(o.engGain.gain, (bus ? 0.6 : 0.32) * (0.55 + 0.45 * Math.max(0, accel)) * (0.6 + 0.4 * Math.min(1, v / 10)), t, 0.06);
    this.to(o.tyreLow.frequency, 250 + 45 * v + 2000 * env.rain, t, 0.06);
    this.to(o.tyreGain.gain, (bus ? 0.5 : 0.4) * Math.min(1, v / 14) * (1 + 0.6 * env.rain), t, 0.06);
    this.to(o.out.gain, 1, t, 0.1);
  }

  // ------------------------------------------------------------------------------------------------ the street
  private street(t: number, now: number, dt: number, eye: ArrayLike<number>, env: SoundEnv): void {
    const ex = eye[0], ez = eye[2];
    // crossings: the nearest few; a tick a second, fast ticks at walk
    const cr = env.crossings, nc = cr ? this.nearest(cr.at, cr.count, ex, ez, CROSSINGS, 40) : 0;
    for (let k = 0; k < CROSSINGS; k++) {
      const v = this.ticks[k];
      if (k >= nc || !cr) { this.to(v.slow.gain, 0, t, 0.1); this.to(v.fast.gain, 0, t, 0.1); continue; }
      const i = this.near[k] * 3, walk = cr.at[i + 2] > 0.5;
      this.place(v.pan, t, cr.at[i], 1.1, cr.at[i + 1], 0.001);
      this.to(v.slow.gain, walk ? 0 : 0.16, t, 0.02); this.to(v.fast.gain, walk ? 0.2 : 0, t, 0.02);
    }
    // bars in the evening and at night
    const hr = env.hour, night = hr >= 12 ? smooth(18, 20.5, hr) : 1 - smooth(1, 2.5, hr);
    const br = env.bars, nb = br && night > 0 ? this.nearest(br.at, br.count, ex, ez, BARS, 70) : 0;
    for (let k = 0; k < BARS; k++) {
      const v = this.bars[k];
      if (k >= nb || !br) { this.to(v.talk.gain, 0, t, 0.3); this.to(v.tune.gain, 0, t, 0.3); continue; }
      const i = this.near[k] * 3, loud = br.at[i + 2] * night;
      this.place(v.pan, t, br.at[i], 1.6, br.at[i + 1], 0.001);
      this.to(v.talk.gain, 0.45 * loud, t, 0.3); this.to(v.tune.gain, 0.3 * loud, t, 0.3);
    }
    // wind: gusts that come and go
    const gust = 0.55 + 0.45 * Math.sin(now * 0.31 + 2 * Math.sin(now * 0.11)) * Math.sin(now * 0.07 + 1);
    this.to(this.gustGain.gain, Math.min(0.35, 0.035 * env.wind * gust), t, 0.3);
    this.to(this.gust.frequency, 250 + 45 * env.wind * gust, t, 0.3);
    this.to(this.whistle.gain, env.wind > 6 ? Math.min(0.35, 0.05 * (env.wind - 6) * gust) : 0, t, 0.4);
    // in mist: gulls overhead and the fog horns at the Gate, far off to the north-west
    const misty = env.mist >= 0.3;
    for (let n = 0; n < GULLS; n++) {
      const g = this.gulls[n];
      g.next -= dt;
      if (!misty || g.next > 0) continue;
      g.next = 5 + this.random() * 14;
      const a = this.random() * TAU, r = 25 + this.random() * 45;
      this.place(g.pan, t, ex + Math.sin(a) * r, eye[1] + 15 + this.random() * 15, ez + Math.cos(a) * r, 0.001);
      g.osc.detune.setValueAtTime((this.random() - 0.5) * 500, t);
      const calls = 2 + Math.floor(this.random() * 3);
      let s = t + 0.01;
      for (let k = 0; k < calls; k++) {
        const len = 0.26 + this.random() * 0.12;
        g.osc.frequency.cancelScheduledValues(s); g.osc.frequency.setValueCurveAtTime(this.gullCurve, s, len);
        g.gain.gain.setValueAtTime(0, s); g.gain.gain.linearRampToValueAtTime(0.25, s + 0.03); g.gain.gain.setTargetAtTime(0, s + len * 0.6, len * 0.2);
        s += len + 0.05 + this.random() * 0.1;
      }
    }
    this.fogNext -= dt;
    if (misty && this.fogNext <= 0) {
      this.fogNext = 28 + this.random() * 6;
      this.place(this.fogPan, t, ex - 0.6 * 600, 20, ez + 0.8 * 600, 0.001);
      const g = this.fogGain.gain, a = 0.5 * Math.min(1, (env.mist - 0.2) * 2);
      this.fog.frequency.setValueAtTime(176, t); this.fog2.frequency.setValueAtTime(88, t);
      g.cancelScheduledValues(t); g.setValueAtTime(0, t); g.linearRampToValueAtTime(a, t + 0.35); g.setValueAtTime(a, t + 2.0);
      this.fog.frequency.setValueAtTime(141, t + 2.0); this.fog2.frequency.setValueAtTime(70.5, t + 2.0);
      g.linearRampToValueAtTime(a * 0.85, t + 3.3); g.linearRampToValueAtTime(0, t + 3.9);
    }
  }

  /** the nearest `want` of a list of x, z, value (three numbers each) within `r` m, into near[]; how many */
  private nearest(at: Float32Array, count: number, ex: number, ez: number, want: number, r: number): number {
    let got = 0;
    for (let i = 0; i < count; i++) {
      const d = (at[i * 3] - ex) ** 2 + (at[i * 3 + 1] - ez) ** 2;
      if (d > r * r) continue;
      if (got < want) { this.near[got] = i; this.nearD[got] = d; got++; continue; }
      let worst = 0;
      for (let k = 1; k < got; k++) if (this.nearD[k] > this.nearD[worst]) worst = k;
      if (d < this.nearD[worst]) { this.near[worst] = i; this.nearD[worst] = d; }
    }
    return got;
  }
}
