import type { FlyCamera } from "../core/flyCamera";
import type { Heights } from "../core/heights";
import type { Props } from "../world/props";
import type { Guest, Traffic } from "../world/traffic/traffic";
import { CarPhysics, HALF_LENGTH, HALF_WIDTH, touch, type Box, type Ground, type Input } from "./carPhysics";

const BUILDING = 8, COUPE = "car.v11";

/** Drive the coupe: F gets in and out, WASD or arrows, Space for the handbrake, C changes the camera, R puts the car back on the road, drag to look around. */
export class Drive {
  readonly car: CarPhysics;
  on = false;
  /** 0 = behind the car, near; 1 = behind, far; 2 = on the bonnet */
  view = 0;
  /** what the driver's feet and hands do now (the sound listens to it) */
  pedals: Readonly<Input> = { gas: 0, brake: 0, steer: 0, hand: true };
  /** what happens before one gets in or out: is given the getting in or out itself */
  enter: ((go: () => void) => void) | null = null;
  private readonly guest: Guest;
  private readonly solid: Box[] = [];
  private sx = 1e9; private sz = 1e9;
  private yaw = 0; private pitch = 0.12; private back = 6; private look = 0; private lookUp = 0; private idle = 0;
  private lastYaw = 0; private lastPitch = 0;
  private readonly eye = { x: 0, y: 0, z: 0 };

  constructor(private readonly camera: FlyCamera, private readonly heights: Heights, private readonly traffic: Traffic, private readonly props: Props) {
    const g: Ground = {
      height: (x, z) => heights.at(x, z),
      kerb: (x, z) => heights.walkAt(x, z) - heights.at(x, z),
      solid: (x, z) => heights.surfaceAt(x, z) === BUILDING,
      grip: (x, z) => { const s = heights.surfaceAt(x, z); return s === 4 ? 0.55 : s === 5 ? 0.6 : 1; },
    };
    this.car = new CarPhysics(g);
    this.guest = { body: 0, paint: 0x6e0d10, m: new Float32Array(16), spin: this.car.spin, steer: 0, lift: this.car.wheels, brake: false, reverse: false };
    addEventListener("keydown", (e) => {
      if (e.repeat) return;
      if (e.code === "KeyF") { if (this.enter) this.enter(() => this.toggle()); else this.toggle(); }
      if (e.code === "KeyR" && this.on && this.bring()) { this.yaw = this.car.yaw; this.look = this.lookUp = 0; this.sx = 1e9; this.eye.x = NaN; }
      if (e.code === "KeyC" && this.on) this.view = (this.view + 1) % 3;
      if (this.on && (e.code === "Space" || e.code.startsWith("Arrow"))) e.preventDefault();
    });
  }

  /** Gets in: the car waits on the nearest lane. Gets out: the camera is free again where it is. */
  toggle(): void {
    const c = this.camera, sim = this.traffic.sim;
    if (this.on) {
      this.on = false;
      c.walking = true;
      const s = Math.sin(this.car.yaw), k = Math.cos(this.car.yaw);
      c.position.set(this.car.x - k * 1.9, this.heights.walkAt(this.car.x - k * 1.9, this.car.z + s * 1.9) + c.eye, this.car.z + s * 1.9);
      return;
    }
    if (!sim) return;
    const there = this.traffic.guest && Math.hypot(this.car.x - c.position.x, this.car.z - c.position.z) < 12;
    if (!there && !this.bring()) return;
    this.on = true;
    this.yaw = this.car.yaw; this.look = this.lookUp = 0; this.pitch = 0.12;
    this.lastYaw = c.yaw; this.lastPitch = c.pitch;
    this.sx = 1e9;
    this.eye.x = NaN;
  }

  /** The coupe comes onto a lane close by where nothing stands in its way for the first metres; at worst onto the nearest one. */
  private bring(): boolean {
    const sim = this.traffic.sim, { x, z } = this.on ? this.car : this.camera.position;
    if (!sim) return false;
    const stands: Box[] = [], length = HALF_LENGTH * 2, width = HALF_WIDTH * 2;
    this.props.solids(x, z, 70, stands);
    const free = (x: number, z: number, heading: number, room: number) => !stands.some((o) => touch({ x, z, heading, length: length + room, width: width + room }, o));
    let n: { x: number; z: number; heading: number } | null = null, tight = 3;
    for (const p of sim.around(x, z, 120)) {
      const bad = !free(p.x, p.z, p.heading, 0.3) ? 2 : [4, 8, 12, 16].some((m) => { const q = p.ahead(m); return !free(q.x, q.z, Math.atan2(q.dx, q.dz), 0.2); }) ? 1 : 0;
      if (bad < tight) { tight = bad; n = p; }
      if (!bad) break;
    }
    if (!n) return false;
    sim.clear(n.x, n.z, 9);
    sim.clear(n.x + Math.sin(n.heading) * 9, n.z + Math.cos(n.heading) * 9, 7);
    this.car.place(n.x, n.z, n.heading);
    this.guest.body = Math.max(0, this.traffic.bodies.findIndex((b) => b.key === COUPE));
    this.traffic.guest = this.guest;
    sim.player = { id: -1, path: null, x: n.x, z: n.z, heading: n.heading, length, v: 0 };
    return true;
  }

  step(dt: number): void {
    const { car, camera: c, guest: g } = this, sim = this.traffic.sim;
    if (!this.traffic.guest || !sim) return;
    const k = (...codes: string[]) => (codes.some((q) => c.keys.has(q)) ? 1 : 0), pad = this.on ? navigator.getGamepads?.()[0] : null;
    const input: Input = { gas: 0, brake: 0, steer: 0, hand: !this.on };
    if (this.on) {
      const dead = (v: number) => (Math.abs(v) < 0.12 ? 0 : v);
      input.gas = Math.max(k("KeyW", "ArrowUp"), pad?.buttons[7]?.value ?? 0);
      input.brake = Math.max(k("KeyS", "ArrowDown"), pad?.buttons[6]?.value ?? 0);
      input.steer = Math.max(-1, Math.min(1, k("KeyD", "ArrowRight") - k("KeyA", "ArrowLeft") + dead(pad?.axes[0] ?? 0)));
      input.hand = !!k("Space") || !!pad?.buttons[0]?.pressed;
    }
    this.pedals = input;
    if (Math.hypot(car.x - this.sx, car.z - this.sz) > 12) { this.sx = car.x; this.sz = car.z; this.props.solids(car.x, car.z, 40, this.solid); }
    const others: Box[] = this.solid.slice();
    for (const o of sim.cars) if (Math.abs(o.x - car.x) < 12 && Math.abs(o.z - car.z) < 12) others.push({ x: o.x, z: o.z, heading: o.heading, length: o.length, width: 1.82, v: o.v });
    car.step(dt, input, others);
    if (this.traffic.riders?.meet(car.x, car.z, car.yaw, car.u, HALF_LENGTH, HALF_WIDTH, dt, this.solid)) car.u *= 0.97;
    this.pose();
    g.steer = car.steer; g.brake = input.brake > 0 && car.u > -0.3; g.reverse = car.u < -0.3;
    Object.assign(sim.player!, { x: car.x, z: car.z, heading: car.yaw, v: Math.max(0, car.u) });
    if (this.on) this.follow(dt);
  }

  private pose(): void {
    const c = this.car, m = this.guest.m, s = Math.sin(c.yaw), k = Math.cos(c.yaw);
    // forward and right along the body's slope; up stands on both
    let fx = s, fy = c.along, fz = k, l = Math.hypot(fx, fy, fz); fx /= l; fy /= l; fz /= l;
    let rx = k, ry = c.across, rz = -s; const d = rx * fx + ry * fy + rz * fz; rx -= fx * d; ry -= fy * d; rz -= fz * d; l = Math.hypot(rx, ry, rz); rx /= l; ry /= l; rz /= l;
    m.set([rx, ry, rz, 0, fy * rz - fz * ry, fz * rx - fx * rz, fx * ry - fy * rx, 0, fx, fy, fz, 0, c.x, c.y, c.z, 1]);
  }

  /** Camera on a soft arm: swings round with the car, stays out of houses and above the ground, leaves room for a look around. */
  private follow(dt: number): void {
    const { car, camera: c, eye } = this, m = this.guest.m;
    const dy = c.yaw - this.lastYaw, dp = c.pitch - this.lastPitch;           // the mouse has turned the camera meanwhile
    if (Math.abs(dy) + Math.abs(dp) > 1e-4) { this.look += dy; this.lookUp = Math.max(-0.5, Math.min(0.9, this.lookUp + dp)); this.idle = 0; } else this.idle += dt;
    if (this.idle > 1.6 && car.speed > 2) { const q = Math.exp(-dt * 2.2); this.look *= q; this.lookUp *= q; }
    const v = car.speed, way = v > 3 && car.u > 0 ? car.yaw + Math.atan2(car.w, car.u) * 0.45 : car.yaw;
    let turn = (way - this.yaw) % 6.283185; if (turn > Math.PI) turn -= 6.283185; if (turn < -Math.PI) turn += 6.283185;
    this.yaw += turn * (1 - Math.exp(-dt * (3.2 + v * 0.12)));
    this.pitch += (0.12 - Math.atan(car.along) * 0.8 - this.pitch) * (1 - Math.exp(-dt * 3.5));
    if (this.view === 2) {
      c.position.set(m[12] + m[8] * 0.55 + m[4] * 1.18, m[13] + m[9] * 0.55 + m[5] * 1.18, m[14] + m[10] * 0.55 + m[6] * 1.18);
      c.yaw = car.yaw + this.look; c.pitch = -Math.atan(car.along) + 0.04 + this.lookUp;
      c.fov = 0.96 + Math.min(0.2, v * 0.003);
    } else {
      const yaw = this.yaw + this.look, pitch = this.pitch + this.lookUp, far = (this.view ? 8.2 : 5.7) + Math.min(1.6, v * 0.03), sy = Math.sin(yaw), cy = Math.cos(yaw), cp = Math.cos(pitch);
      const tx = car.x, ty = car.y + 1.12, tz = car.z;
      let room = far;
      for (let d = 1; d <= far; d += 0.4) if (this.heights.surfaceAt(tx - sy * cp * d, tz - cy * cp * d) === BUILDING) { room = Math.max(1.6, d - 0.6); break; }
      this.back += (room - this.back) * (1 - Math.exp(-dt * (room < this.back ? 18 : 3)));
      const px = tx - sy * cp * this.back, pz = tz - cy * cp * this.back, py = Math.max(ty + Math.sin(pitch) * this.back + 0.35, this.heights.walkAt(px, pz) + 0.45);
      if (Number.isNaN(eye.x) || Math.hypot(px - eye.x, pz - eye.z) > 20) { eye.x = px; eye.y = py; eye.z = pz; this.back = room; }
      eye.x = px; eye.z = pz; eye.y += (py - eye.y) * (1 - Math.exp(-dt * 12));
      c.position.set(eye.x, eye.y, eye.z);
      c.yaw = yaw; c.pitch = Math.atan2(eye.y - ty - 0.25, this.back);
      c.fov = 0.92 + Math.min(0.24, v * 0.0042);
    }
    c.rotation.set(c.pitch, c.yaw, 0);
    this.lastYaw = c.yaw; this.lastPitch = c.pitch;
  }
}
