import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { Scene } from "@babylonjs/core/scene";
import type { FlyCamera } from "../core/flyCamera";
import type { Env } from "../core/env";
import type { Heights } from "../core/heights";
import type { Movers } from "../core/movers";
import type { Box } from "../game/carPhysics";
import type { Drive } from "../game/drive";
import type { Props } from "../world/props";
import type { StreetLights } from "../world/streetLights";
import type { Traffic } from "../world/traffic/traffic";
import { Figure } from "./figure";
import { LampShade } from "./lampShade";
import { Shops } from "./shops";
import { Moves } from "./moves";
import { Seat } from "./seat";
import { Hem, Tail } from "./strands";
import { JOG, RUN, WALK, Walker, type Ground } from "./walker";
import { Walls } from "./walls";

const BUILDING = 8, WATER = 6, WIDE = 0.27;
const turned = (a: number) => { a %= 6.283185307; return a > Math.PI ? a - 6.283185307 : a < -Math.PI ? a + 6.283185307 : a; };

/** The player on foot: G takes her for a walk and lets the camera fly again, WASD walks, Shift runs, F gets into the car. */
export class Player {
  /** the camera is behind her */
  on = false;
  figure: Figure | null = null;
  walker: Walker | null = null;
  /** where she is and how she moves, for the cars; null while she drives or isn't there */
  person: { x: number; z: number; vx: number; vz: number } | null = null;
  private readonly own = { x: 0, z: 0, vx: 0, vz: 0 };
  /** milliseconds of script for her in the last frame, averaged */
  cost = 0;
  private tail: Tail | null = null;
  private hem: Hem | null = null;
  private seat: Seat | null = null;
  private lampShade: LampShade | null = null; private shops: Shops | null = null;
  /** she can't be drawn here: the city goes on without her, and G walks the camera as before */
  private lost = false;
  private wished = false;
  private stands = false;
  private inCar = false;
  private readonly solid: (Box & { crown?: number })[] = [];
  private readonly trees: { x: number; y: number; z: number; r: number }[] = [];
  private readonly close: { x: number; z: number; hx: number; hz: number; a: number; b: number; v: number }[] = [];
  private sx = 1e9; private sz = 1e9; private look = 0; private fresh = false;
  private back = 0; private side = 0.34; private ty = NaN; private tx = 0; private tz = 0; private lastYaw = 0; private lastPitch = 0; private idle = 0; private ran = 0; private far = 3.3;
  private readonly walls: Walls;
  private readonly dark: HTMLElement;
  private at: { x: number; z: number; yaw: number } | null = null;
  private readonly spot = { x: 0, z: 0 };

  constructor(private readonly scene: Scene, private readonly camera: FlyCamera, private readonly heights: Heights, private readonly props: Props, private readonly traffic: Traffic, private readonly drive: Drive, private readonly movers: Movers, private readonly shadows: CascadedShadowGenerator, private readonly env: Env, private readonly lamps: StreetLights) {
    this.walls = new Walls((x, z) => heights.walkAt(x, z));
    this.dark = document.createElement("div");
    this.dark.style.cssText = "position:fixed;inset:0;background:#000;opacity:0;pointer-events:none;transition:opacity .22s;z-index:3";
    document.body.append(this.dark);
    addEventListener("keydown", (e) => { if (e.code === "KeyG" && !e.repeat && !drive.on) { if (this.lost) camera.walking = !camera.walking; else this.toggle(); } });
    drive.enter = (go) => this.fade(go);
  }

  async load(): Promise<void> {
    try { await this.come(); } catch (e) { this.leave(e); return; }
    const watch = setInterval(() => {
      const why = this.figure!.trouble;
      if (why) this.leave(new Error(why));
      if (why || this.figure!.ready) clearInterval(watch);
    }, 250);
  }

  /** without her */
  private leave(e: unknown): void {
    console.warn("no girl:", e);
    this.lampShade?.dispose(); this.figure?.dispose();
    this.camera.walking = this.on || (this.wished && !this.drive.on);
    this.figure = this.walker = this.lampShade = this.person = null;
    this.on = this.stands = this.wished = this.inCar = false; this.lost = true;
    if (this.traffic.guest) this.traffic.guest.driven = false;
  }

  private async come(): Promise<void> {
    const [figure, moves, shops] = await Promise.all([Figure.load(this.scene, "assets/player/", "girl", this.movers), Moves.load("assets/player/moves.bin"), Shops.load("assets/player/shops.bin")]);
    this.figure = figure; this.shops = shops;
    figure.casts(this.shadows);
    const h = this.heights, walls = this.walls, slope = { x: 0, y: 1, z: 0 };
    const ground: Ground = {
      level: (x, z) => walls.step(x, z, h.walkAt(x, z)),
      slope: (x, z, out) => { if (walls.onSteps(x, z)) { out[0] = out[1] = 0; return; } h.normalTo(x, z, slope, 0.6); out[0] = -slope.x / slope.y; out[1] = -slope.z / slope.y; },
    };
    this.walker = new Walker(figure.rig, moves, ground);
    this.walker.block = (w, x, z) => this.keepOut(w, x, z);
    this.tail = new Tail(figure.rig, ["tail2", "tail3", "tail4"], [0, 1.3, -0.105], [0.42, 0.2, 0.12]);
    this.hem = new Hem(figure.rig);
    this.seat = new Seat(figure.rig);
    this.lampShade = new LampShade(this.scene, figure.rig, this.env, this.lamps, ground.level);
    figure.looks.lamp = this.lampShade.lamp;
    await this.lampShade.ready();
    // drawn once far below, so that nothing has to be prepared when she is wanted
    figure.put(this.camera.position.x, -500, this.camera.position.z, 0);
    figure.finish();
    if (this.at) this.stand(this.at.x, this.at.z, this.at.yaw);
    if (this.wished) this.toggle(true);
  }

  /** on or off her; before she is loaded only the wish */
  toggle(on = !this.on && !this.wished): void {
    this.wished = on;
    if (!this.walker || on === this.on) return;
    const c = this.camera, w = this.walker;
    this.on = on;
    c.walking = false;
    if (!on) return;
    if (!this.stands || Math.hypot(w.x - c.position.x, w.z - c.position.z) > 25) this.stand(c.position.x + Math.sin(c.yaw) * 2.6, c.position.z + Math.cos(c.yaw) * 2.6, c.yaw);
    this.ty = NaN; c.pitch = 0.1;
  }

  /** Puts her on the nearest free spot. */
  stand(x: number, z: number, yaw: number): void {
    this.at = { x, z, yaw };
    if (!this.walker) return;
    for (let r = 0; r < 60 && this.taken(x, z); r++) { const a = r * 2.4, d = 0.9 * Math.sqrt(r + 1) * 1.6; x = this.at.x + Math.sin(a) * d; z = this.at.z + Math.cos(a) * d; }
    this.walker.reset(x, z, yaw); this.tail!.reset(); this.hem!.reset(); this.stands = this.fresh = true; this.sx = 1e9; this.ty = NaN;
  }

  private taken(x: number, z: number): boolean {
    for (let i = -1; i < 2; i++) for (let k = -1; k < 2; k++) { const s = this.heights.surfaceAt(x + i * WIDE, z + k * WIDE); if (s === BUILDING || s === WATER) return true; }
    return false;
  }

  private fade(go: () => void): void {
    if (!this.on && !(this.drive.on && this.stands)) { go(); return; }
    this.dark.style.opacity = "1";
    setTimeout(() => { go(); setTimeout(() => { this.dark.style.opacity = "0"; }, 90); }, 230);
  }

  /** once per frame, after the camera's own step and the car's */
  step(dt: number): void {
    const { figure, walker, drive, camera: c } = this;
    if (!figure || !walker) return;
    const t0 = performance.now(), guest = this.traffic.guest;
    if (guest) guest.driven = true;
    if (drive.on && guest) {
      this.inCar = true; this.on = false; this.person = null;
      this.seat!.pose(guest.turn ?? 0, drive.car.u, dt);
      figure.hang(this.seat!.place(guest.m));
      figure.looks.blink = 0; figure.looks.shops.fill(0);
      figure.finish(false);
      this.lampShade!.update(0, 0, 0, figure.world, false);
      figure.shown = drive.view !== 2;
      figure.level(Math.hypot(guest.m[12] - c.position.x, guest.m[14] - c.position.z));
    } else {
      if (this.inCar) {                                                // she gets out on the driver's side
        this.inCar = false;
        const k = drive.car, x = k.x - Math.cos(k.yaw) * 1.35 + Math.sin(k.yaw) * 0.1, z = k.z + Math.sin(k.yaw) * 1.35 + Math.cos(k.yaw) * 0.1;
        this.stand(x, z, k.yaw); this.wished = this.on = true; c.walking = false; c.yaw = k.yaw + 0.35; c.pitch = 0.1;
      }
      if (!this.stands) return;
      const far = Math.hypot(walker.x - c.position.x, walker.z - c.position.z);
      if (!this.on && far > 220) { figure.shown = false; this.lampShade!.update(0, 0, 0, figure.world, false); return; }
      let wx = 0, wz = 0, pace = WALK;
      if (this.on) {
        const k = (q: string) => (c.keys.has(q) ? 1 : 0), pad = navigator.getGamepads?.()[0], dead = (v = 0) => (Math.abs(v) < 0.15 ? 0 : v);
        const f = k("KeyW") - k("KeyS") - dead(pad?.axes[1]), r = k("KeyD") - k("KeyA") + dead(pad?.axes[0]), sy = Math.sin(c.yaw), cy = Math.cos(c.yaw), l = Math.max(1, Math.hypot(f, r));
        c.yaw += (k("ArrowRight") - k("ArrowLeft") + dead(pad?.axes[2]) * 1.6) * dt * 1.7;
        c.pitch += (k("ArrowDown") - k("ArrowUp") + dead(pad?.axes[3])) * dt;
        wx = (sy * f + cy * r) / l; wz = (cy * f - sy * r) / l;
        const run = c.keys.has("ShiftLeft") || c.keys.has("ShiftRight") || !!pad?.buttons[0]?.pressed;
        this.ran = run && (f || r) ? this.ran + dt : 0;
        if (run) pace = this.ran > 2.2 ? RUN : JOG;
      }
      this.around(dt);
      const o = (this.person = this.own); o.x = walker.x; o.z = walker.z; o.vx = Math.sin(walker.yaw) * walker.speed; o.vz = Math.cos(walker.yaw) * walker.speed;
      walker.look = this.on && far < 9 ? turned(c.yaw - walker.yaw) : NaN;
      walker.lookUp = c.pitch;
      walker.step(dt, wx, wz, pace);
      figure.put(walker.x, walker.y, walker.z, walker.yaw);
      this.tail!.step(dt, figure.world);
      this.hem!.step(dt, figure.world);
      figure.looks.blink = walker.blink;
      this.shops?.at(walker.x, walker.z, this.env.hours, this.env.night, figure.looks.shops);
      figure.finish();
      if (this.on) this.follow(dt); else figure.shown = true;
      this.lampShade!.update(walker.x, walker.y, walker.z, figure.world, far < 60);
      figure.level(Math.hypot(walker.x - c.position.x, walker.y + 1 - c.position.y, walker.z - c.position.z));
    }
    this.cost += (performance.now() - t0 - this.cost) * 0.05;
  }

  /** what stands around her, looked up again now and then */
  private around(dt: number): void {
    const w = this.walker!;
    this.walls.around(w.x, w.z);
    if (Math.hypot(w.x - this.sx, w.z - this.sz) > 7) { this.sx = w.x; this.sz = w.z; this.props.solids(w.x, w.z, 14, this.solid); this.look = 0;
      this.trees.length = 0; for (const o of this.solid) if (o.crown) this.trees.push({ x: o.x, y: this.heights.walkAt(o.x, o.z), z: o.z, r: o.crown * 0.9 });
    }
    this.look -= dt;
    if (this.look > 0) return;
    const { close, traffic } = this;
    // again in a moment, but in the next frame while a car drives past right here
    this.look = 0.12; for (const o of close) if (o.v > 0.3) this.look = 0;
    close.length = 0;
    const take = (x: number, z: number, heading: number, length: number, width: number, v = 0) => {
      const r = v > 0.3 ? 9 : 5; if (Math.abs(x - w.x) < r && Math.abs(z - w.z) < r) close.push({ x, z, hx: Math.sin(heading), hz: Math.cos(heading), a: length / 2, b: width / 2, v });
    };
    for (const o of this.solid) take(o.x, o.z, o.heading, o.length, o.width);
    for (const o of traffic.sim?.cars ?? []) take(o.x, o.z, o.heading, o.length, 1.82, o.v);
    if (traffic.guest) { const m = traffic.guest.m; take(m[12], m[14], Math.atan2(m[8], m[10]), 4.4, 1.8); }
  }

  /** Houses, water, cars and poles: she is pushed out sideways and so slides along. */
  private keepOut(w: Walker, fromX: number, fromZ: number): void {
    const { heights, close, walls } = this, p = this.spot;
    let hit = false;
    p.x = w.x; p.z = w.z;
    for (let round = 0; round < 3; round++) {
      for (const o of close) {
        const dx = p.x - o.x, dz = p.z - o.z, f = dx * o.hx + dz * o.hz, r = dx * o.hz - dz * o.hx, qf = Math.max(-o.a, Math.min(o.a, f)), qr = Math.max(-o.b, Math.min(o.b, r));
        let ef = f - qf, er = r - qr; const d = ef * ef + er * er;
        if (d >= WIDE * WIDE) continue;
        if (d > 1e-6) { const k = WIDE / Math.sqrt(d) - 1; ef *= k; er *= k; }
        else { const a = o.a - Math.abs(f), b = o.b - Math.abs(r); if (a < b) { ef = Math.sign(f || 1) * (a + WIDE); er = 0; } else { er = Math.sign(r || 1) * (b + WIDE); ef = 0; } }
        const mx = ef * o.hx + er * o.hz, mz = ef * o.hz - er * o.hx;
        p.x += mx; p.z += mz;
        if (o.v > 1 && !round) {
          // the car that couldn't stop throws her ahead of it and to the side on which she stands
          const side = Math.sign(r || 1), ahead = f > 0 ? Math.min(o.v * 0.75, 4.2) : 0.3, away = side * (1.1 + Math.min(o.v, 8) * 0.22);
          hit = true; w.shove(o.hx * ahead + o.hz * away, o.hz * ahead - o.hx * away);
        }
      }
      walls.push(p, WIDE + 0.06);
    }
    // where no wall is known the map of the ground has the last word; the edge between its squares is smoothed, or she would hang on their corners
    const s = (x: number, z: number) => { const c = heights.surfaceAt(x, z); return c === WATER || (c === BUILDING && !walls.ready) ? 1 : 0; };
    const f = (x: number, z: number) => { const i = Math.floor(x - 0.5) + 0.5, k = Math.floor(z - 0.5) + 0.5, u = x - i, v = z - k; return (s(i, k) * (1 - u) + s(i + 1, k) * u) * (1 - v) + (s(i, k + 1) * (1 - u) + s(i + 1, k + 1) * u) * v; };
    const c = heights.surfaceAt(p.x, p.z);
    if ((c === WATER || !walls.ready || c === 0) && f(p.x, p.z) > 0.25) {
      const gx = f(p.x + 0.4, p.z) - f(p.x - 0.4, p.z), gz = f(p.x, p.z + 0.4) - f(p.x, p.z - 0.4), l = Math.hypot(gx, gz);
      if (l > 0.05) { const k = Math.min(0.1, (f(p.x, p.z) - 0.25) * 0.8) / l; p.x -= gx * k; p.z -= gz * k; } else { p.x = fromX; p.z = fromZ; }
    }
    // pressed into a corner: she stays
    if (Math.hypot(p.x - fromX, p.z - fromZ) > (hit ? 1.5 : 0.35)) { p.x = fromX; p.z = fromZ; }
    w.x = p.x; w.z = p.z;
  }

  /** With a wall right behind the camera one would be inside her: when nobody turns it, it swings round to the nearest side with room; at once when she has just been put there. */
  private swing(dt: number): void {
    const { camera: c, walls: W, walker } = this, w = walker!, room = (a: number) => W.free(w.x, w.z, -Math.sin(a), -Math.cos(a), 2.8);
    if (this.fresh && W.ready) { this.fresh = false; this.back = 0; this.idle = 9; } else if (this.idle < 0.9) return;
    const now = this.idle === 9;
    if (room(c.yaw) > (now ? 2 : 1.35)) return;
    for (let k = 1; k < 13; k++) for (const s of [1, -1]) if (room(c.yaw + s * k * 0.2) >= 2.4) {
      c.yaw += s * (now ? k * 0.2 + 0.15 : Math.min(k * 0.2 + 0.15, dt * 1.6));
      return;
    }
  }

  /** how far back the camera can go before a trunk stands between or it is among the leaves (from the steps before a house it looks through the trees) */
  private clear(x: number, z: number, dx: number, dz: number, up: number, room: number): number {
    const a = dx * dx + dz * dz;
    if (a < 0.04) return room;
    for (const o of this.trees) for (let k = 0; k < 2; k++) {
      if (k && this.ty + up * room < o.y + 2.3) continue;
      const r = k ? o.r : 0.3, px = x - o.x, pz = z - o.z, b = px * dx + pz * dz, c = px * px + pz * pz - r * r, q = b * b - a * c;
      if (c < 0) { if (k) room = Math.min(room, 1.2); continue; }
      if (q <= 0 || b >= 0) continue;
      const t = (-b - Math.sqrt(q)) / a;
      if (t < room + 0.3) room = Math.max(Math.min(room, 1.2), t - 0.3);
    }
    return room;
  }

  /** Over the right shoulder; never in a house, never below the ground; close to a wall it goes up and she isn't drawn when it would be inside her. */
  private follow(dt: number): void {
    const { camera: c, walker, heights, figure } = this, w = walker!;
    const dy = c.yaw - this.lastYaw, moved = Math.abs(dy) + Math.abs(c.pitch - this.lastPitch) > 1e-4;
    this.idle = moved ? 0 : this.idle + dt;
    if (this.idle > 1.4 && w.speed > 0.8) { const d = turned(w.yaw - c.yaw); if (Math.abs(d) < 2.3) c.yaw += Math.sin(d) * (1 - Math.exp(-dt * 0.9)); }
    c.pitch = Math.max(-0.75, Math.min(1.2, c.pitch));
    this.swing(dt);
    const sy = Math.sin(c.yaw), cy = Math.cos(c.yaw), cp = Math.cos(c.pitch), sp = Math.sin(c.pitch), y = w.y + 1.5;
    if (Number.isNaN(this.ty) || Math.hypot(w.x - this.tx, w.z - this.tz) > 4) { this.tx = w.x; this.tz = w.z; this.ty = y; this.back = 0; }
    const near = 1 - Math.exp(-dt * 16);
    this.tx += (w.x - this.tx) * near; this.tz += (w.z - this.tz) * near; this.ty += (y - this.ty) * (1 - Math.exp(-dt * 9));
    this.far += ((w.speed > 2 ? 3.9 : 3.35) - this.far) * (1 - Math.exp(-dt * 2));
    // room to the side first, then backwards; close to a wall she stands further to the side of the picture
    const W = this.walls, want = 0.36 + 0.24 * Math.max(0, 1 - this.back / 1.7), side = Math.max(0, W.free(this.tx, this.tz, cy, -sy, want + 0.3) - 0.3);
    this.side += (side - this.side) * (1 - Math.exp(-dt * (side < this.side ? 20 : 7)));
    const ox = this.tx + cy * this.side, oz = this.tz - sy * this.side, room = this.clear(ox, oz, -sy * cp, -cy * cp, sp, Math.max(0.3, Math.min(this.far, W.free(ox, oz, -sy, -cy, this.far * cp + 0.3) / Math.max(cp, 0.2) - 0.28)));
    if (this.back === 0) this.back = room;
    this.back += (room - this.back) * (1 - Math.exp(-dt * (room < this.back ? 30 : 3.2)));
    const px = ox - sy * cp * this.back, pz = oz - cy * cp * this.back, low = this.walls.step(px, pz, heights.walkAt(px, pz)) + 0.28, py = Math.max(low, this.ty + sp * this.back + Math.max(0, 1.5 - this.back) * 0.22);
    c.position.set(px, py, pz);
    c.fov = 0.87;
    c.rotation.set(c.pitch, c.yaw, 0);
    figure!.shown = Math.hypot(px - w.x, pz - w.z) > 0.62;
    this.lastYaw = c.yaw; this.lastPitch = c.pitch;
  }
}
