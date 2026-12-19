import { FreeCamera } from "@babylonjs/core/Cameras/freeCamera";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import type { Scene } from "@babylonjs/core/scene";

/** Look by dragging, with the arrow keys, or with the mouse captured after a click; WASD to move, E and Q for up and down, Shift to go fast. */
export class FlyCamera extends FreeCamera {
  yaw = 0;
  pitch = 0;
  walking = false;
  eye = 1.7;
  readonly keys = new Set<string>();
  private readonly vel = new Vector3();

  constructor(scene: Scene, private readonly canvas: HTMLCanvasElement, private readonly ground: (x: number, z: number) => number) {
    super("camera", Vector3.Zero(), scene);
    this.inputs.clear();
    this.minZ = 0.15;
    this.maxZ = 60000;
    this.fov = 0.96;
    const turn = (dx: number, dy: number, k: number) => {
      this.yaw += dx * k;
      this.pitch = Math.min(1.5, Math.max(-1.5, this.pitch + dy * k));
    };
    canvas.style.touchAction = "none";
    let held: number | null = null, moved = 0, px = 0, py = 0;
    canvas.addEventListener("pointerdown", (e) => {
      if (this.locked || held !== null) return;
      held = e.pointerId;
      moved = 0;
      px = e.clientX;
      py = e.clientY;
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (this.locked || e.pointerId !== held) return;
      const dx = e.clientX - px, dy = e.clientY - py;
      px = e.clientX;
      py = e.clientY;
      moved += Math.abs(dx) + Math.abs(dy);
      turn(dx, dy, 0.0035);
    });
    const release = (e: PointerEvent) => { if (e.pointerId === held) held = null; };
    canvas.addEventListener("pointerup", release);
    canvas.addEventListener("pointercancel", release);
    // a click without a drag captures the mouse, where the browser allows it
    canvas.addEventListener("click", () => {
      if (moved > 5 || this.locked) return;
      try {
        void Promise.resolve(canvas.requestPointerLock?.()).catch(() => undefined);
      } catch { /* dragging and the arrow keys still work */ }
    });
    addEventListener("mousemove", (e) => {
      if (this.locked) turn(e.movementX, e.movementY, 0.0019);
    });
    addEventListener("keydown", (e) => this.keys.add(e.code));
    addEventListener("keyup", (e) => this.keys.delete(e.code));
    addEventListener("blur", () => this.keys.clear());
  }

  get locked(): boolean {
    return document.pointerLockElement === this.canvas;
  }

  step(dt: number): void {
    const k = (c: string) => (this.keys.has(c) ? 1 : 0);
    this.yaw += (k("ArrowRight") - k("ArrowLeft")) * dt * 1.5;
    this.pitch = Math.min(1.5, Math.max(-1.5, this.pitch + (k("ArrowDown") - k("ArrowUp")) * dt * 1.0));
    const f = k("KeyW") - k("KeyS"), s = k("KeyD") - k("KeyA"), u = k("KeyE") - k("KeyQ");
    const run = this.keys.has("ShiftLeft");
    const speed = this.walking ? (run ? 7 : 1.9) : Math.min(260, 14 + Math.max(0, this.position.y - this.ground(this.position.x, this.position.z)) * 0.55) * (run ? 4 : 1);
    const sy = Math.sin(this.yaw), cy = Math.cos(this.yaw), sp = this.walking ? 0 : Math.sin(this.pitch), cp = this.walking ? 1 : Math.cos(this.pitch);
    const want = new Vector3(sy * cp * f + cy * s, -sp * f + (this.walking ? 0 : u), cy * cp * f - sy * s);
    const l = want.length();
    if (l > 1) want.scaleInPlace(1 / l);
    Vector3.LerpToRef(this.vel, want.scaleInPlace(speed), 1 - Math.exp(-dt * 9), this.vel);
    this.position.addInPlace(this.vel.scale(dt));
    const g = this.ground(this.position.x, this.position.z);
    if (this.walking) this.position.y += (g + this.eye - this.position.y) * (1 - Math.exp(-dt * 14));
    else this.position.y = Math.max(this.position.y, g + 0.6);
    this.rotation.set(this.pitch, this.yaw, 0);
  }
}
