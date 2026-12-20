import { Bank } from "./bank";
import { Cars, type Streets } from "./cars";
import { Coupe, type Driven, type Ear } from "./coupe";
import { clamp, Desk } from "./desk";
import { Feet, Passers, type Treads } from "./feet";
import { EarMap, Is } from "./map";
import { PACKS } from "./packs";
import { Room } from "./room";
import { Town, type Lights, type Sky } from "./town";
import type { Walker } from "../player/walker";

const DIR = "assets/sound/", KEEP = "sf.muted";

/** what the sound looks at in the game; nothing of it is changed here */
export interface Scenery {
  camera: { position: { x: number; y: number; z: number }; yaw: number };
  heights: { surfaceAt(x: number, z: number): number; walkAt(x: number, z: number): number };
  env: Sky;
  traffic: Streets;
  signals: Lights;
  drive: Driven;
  player: { on: boolean; walker: Walker | null } | null;
  /** the others on foot */
  crowd: Treads | null;
}

/** Everything one hears, on one desk. Made for the game (Sound) and, second for second, for the tests (tools/sound/render.mjs). */
export class Mix {
  readonly desk: Desk;
  private readonly bank = new Bank();
  private coupe: Coupe | null = null;
  private feet: Feet | null = null;
  private others: Passers | null = null;
  private cars: Cars | null = null;
  private town: Town | null = null;
  private room: Room | null = null;
  private readonly ear: Ear = { x: 0, z: 0, yaw: 0, up: 0, vx: 0, vz: 0 };
  private clock = 0; private due = 0; private turn = 0; private was = 0; private duck = 1; private kept = 0;
  /** all packs are there */
  whole = false;

  constructor(ctx: BaseAudioContext, private readonly game: Scenery, private readonly chance: () => number = Math.random, open = 1) { this.desk = new Desk(ctx, open); }

  /** One pack after another; each is heard as soon as it is there. */
  async load(dir = DIR): Promise<void> {
    const { desk, bank, game, chance } = this, ctx = desk.ctx, at = (x: number, z: number) => game.heights.surfaceAt(x, z), wet = () => game.env.wetness;
    const steps = async () => { await bank.load(ctx, dir + PACKS.steps, /./); this.feet = new Feet(desk, bank, at, (x, z) => game.heights.walkAt(x, z), wet, chance); this.others = new Passers(desk, bank, at, wet, chance); };
    const coupe = async () => { await bank.load(ctx, dir + PACKS.coupe, /^(roll|air|gears|squeal|slide)/); this.coupe = new Coupe(desk, bank, at, wet, chance); };
    // what is needed first comes first
    if (game.drive.on) { await coupe(); await steps(); } else { await steps(); await coupe(); }
    await bank.load(ctx, dir + PACKS.town, /^(bed_|loop_(hum|cable))/);
    this.town = new Town(desk, bank, new EarMap(bank.raw("map")), game.env, game.signals, chance);
    this.room = new Room(desk, bank);
    await bank.load(ctx, dir + PACKS.cars, /^(bus_|trolley_|tyre_wet|air_|door_|chime)/);
    this.cars = new Cars(desk, bank, at, () => this.town!.here[Is.wires], game.signals, chance);
    // what only comes now and then may come later
    await bank.load(ctx, dir + PACKS.events, /^(bed_|loop_|hard_walk|foghorn|jet|siren|crow|dog|gull|parrots)/);
    this.whole = true;
  }

  /** the gear one hears */
  get gear(): number | null { return this.coupe && this.game.drive.on ? this.coupe.gear : null; }

  /** Every frame: moments at once, gliding things some 18 times a second, each in a frame of its own. */
  frame(dt: number): void {
    const { game, ear } = this, c = game.camera, p = c.position;
    if (dt > 0) { const k = Math.min(1, dt * 8), vx = (p.x - ear.x) / dt, vz = (p.z - ear.z) / dt, jumps = vx * vx + vz * vz > 6400; ear.vx = jumps ? 0 : ear.vx + (vx - ear.vx) * k; ear.vz = jumps ? 0 : ear.vz + (vz - ear.vz) * k; }
    ear.x = p.x; ear.z = p.z; ear.yaw = c.yaw;
    this.clock += dt;
    this.coupe?.frame(dt, game.drive);
    this.feet?.frame(game.player?.walker ?? null, !!game.player?.on, ear);
    if (game.crowd) this.others?.frame(game.crowd, !game.drive.on && ear.up < 9, ear);
    if (this.clock < this.due) return;
    this.due = Math.max(this.due + 0.0183, this.clock);
    this.turn = (this.turn + 1) % 3;
    if (this.turn === 0) { this.coupe?.tick(game.drive, ear); return; }
    if (this.turn === 1) { if (game.traffic.sim) this.cars?.tick(this.clock - this.was, game.traffic, ear, game.env.wetness, this.duck); this.was = this.clock; return; }
    // the rest is less in a hurry
    const d = game.drive, own = d.on ? clamp(1 - Math.abs(d.car.u) / 22, 0, 1) : 1, step = 3 * Math.max(0.0183, dt);
    ear.up = Math.max(0, p.y - game.heights.walkAt(p.x, p.z) - 2.5);
    this.duck = d.on ? (d.view === 2 ? 0.45 : 0.6) * (0.55 + 0.45 * own) + (d.view === 2 ? 0 : 0.1) : 1;
    if (this.town) { this.town.tick(step, ear, this.duck); this.room!.tick(step, this.town.here, ear.up); }
    this.cars?.scan(game.traffic, ear, game.env.wetness);
    // what is needed next wakes up, what nobody needs goes to sleep
    if (d.on) this.kept = 0; else if (this.feet && (this.kept -= step) < 0) { this.kept = 1; this.feet.keep(ear); }
    this.bank.sweep(step);
  }
}

/**
 * The game's sound. Nothing is loaded before the first picture is on the screen and somebody has clicked or pressed a key (browsers want that). M turns it off and on again, and that is
 * remembered. While the page is hidden it is silent.
 */
export class Sound {
  muted: boolean;
  private mix: Mix | null = null;
  private ctx: AudioContext | null = null;
  private touched = false; private off = 0;
  /** what went wrong, if anything did: the game goes on without sound */
  trouble = "";

  constructor(private readonly game: Scenery) {
    this.muted = read() === "1";
    const touch = () => { this.touched = true; if (this.ctx && this.ctx.state !== "running" && !this.muted && !document.hidden) void this.ctx.resume(); };
    addEventListener("pointerdown", touch, { capture: true, passive: true });
    addEventListener("keydown", (e) => {
      touch();
      if (e.code === "KeyM" && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey) this.mute(!this.muted);
    }, { capture: true });
    document.addEventListener("visibilitychange", () => this.wake());
  }

  get gear(): number | null { return this.muted ? null : this.mix?.gear ?? null; }

  mute(on: boolean): void { this.muted = on; try { localStorage.setItem(KEEP, on ? "1" : "0"); } catch { /* remembers nothing, then */ } this.wake(); }

  /** plays or rests: silent when muted or hidden, and then the audio thread has nothing to do either */
  private wake(): void {
    const { ctx, mix } = this;
    if (!ctx || !mix) return;
    clearTimeout(this.off);
    if (this.muted || document.hidden) { mix.desk.open(0, 0.04); this.off = window.setTimeout(() => void ctx.suspend(), 260); }
    else void ctx.resume().then(() => { if (!this.muted && !document.hidden) mix.desk.open(1, 0.12); });
  }

  /** every frame; `there`: the first picture is on the screen */
  frame(dt: number, there: boolean): void {
    if (this.mix) { if (!this.muted) this.mix.frame(dt); return; }
    if (!there || !this.touched || this.muted || this.trouble) return;
    try {
      this.ctx = new AudioContext({ sampleRate: 48000, latencyHint: "interactive" });
      this.mix = new Mix(this.ctx, this.game, Math.random, 0);
      this.wake();
      this.mix.load().catch((e) => { this.trouble = String(e); console.warn("no sound:", e); });
    } catch (e) { this.trouble = String(e); console.warn("no sound:", e); }
  }
}

function read(): string | null { try { return localStorage.getItem(KEEP); } catch { return null; } }
