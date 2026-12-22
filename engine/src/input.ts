/**
 * The driver's hands and feet, from the keyboard and a gamepad (the standard mapping Chrome gives Xbox and PlayStation pads, on macOS, Windows and Linux).
 *   const hands = new Input(); each frame: hands.read(dt); car.step(dt, hands); and hands.view / hands.lamps / hands.blink / hands.horn as they are now.
 * Keyboard: W or Up gas, S or Down brake (held at a standstill: reverse), A D or Left Right steer, Space handbrake, C camera, L lamps, Q E blinkers, H horn.
 * Pad: right trigger gas, left trigger brake, left stick steer, A (cross) handbrake, Y (triangle) camera, B (circle) lamps, LB RB blinkers, left stick press horn.
 * Only while `on`: then the keys it uses are its own (no page scrolling with Space and the arrows).
 */
import type { Controls, View } from "./drive";

const VIEWS: View[] = ["behind", "bonnet", "inside"];
const GAS = ["KeyW", "ArrowUp"], BRAKE = ["KeyS", "ArrowDown"], LEFT = ["KeyA", "ArrowLeft"], RIGHT = ["KeyD", "ArrowRight"];
const MINE = new Set([...GAS, ...BRAKE, ...LEFT, ...RIGHT, "Space", "KeyC", "KeyL", "KeyQ", "KeyE", "KeyH"]);
/** stick: what is ignored round the middle, and the curve beyond it (finer near the middle) */
const DEAD = 0.08, CURVE = 1.6;

export class Input implements Controls {
  gas = 0; brake = 0; steer = 0; hand = 0;
  /** camera, head lamps switched on, blinkers (-1 left, 0, 1 right), horn held */
  view: View = "behind"; lamps = false; blink = 0; horn = false;
  /** whether it drives now (else the keys are the page's) */
  on = true;
  /** a pad was used last (for what the page says about the controls) */
  pad = false;
  private readonly keys = new Set<string>();
  private readonly was = new Uint8Array(16);
  private keySteer = 0;

  constructor(target: Window = window) {
    target.addEventListener("keydown", (e) => {
      if (!this.on || !MINE.has(e.code)) return;
      e.preventDefault();
      if (e.repeat) return;
      this.keys.add(e.code); this.pad = false;
      if (e.code === "KeyC") this.next();
      else if (e.code === "KeyL") this.lamps = !this.lamps;
      else if (e.code === "KeyQ") this.blink = this.blink < 0 ? 0 : -1;
      else if (e.code === "KeyE") this.blink = this.blink > 0 ? 0 : 1;
    });
    target.addEventListener("keyup", (e) => { this.keys.delete(e.code); });
    target.addEventListener("blur", () => { this.keys.clear(); });
  }

  private next(): void { this.view = VIEWS[(VIEWS.indexOf(this.view) + 1) % VIEWS.length]; }
  private edge(b: readonly GamepadButton[], i: number): boolean { const now = b[i]?.pressed ? 1 : 0, was = this.was[i]; this.was[i] = now; return now === 1 && was === 0; }
  private any(list: string[]): boolean { for (const k of list) if (this.keys.has(k)) return true; return false; }

  /** This frame's controls. Keys steer as a thumb would: the wheel goes over in about a third of a second and comes back a little faster. */
  read(dt: number): void {
    if (!this.on) { this.gas = this.brake = this.steer = this.hand = 0; this.horn = false; return; }
    const want = (this.any(RIGHT) ? 1 : 0) - (this.any(LEFT) ? 1 : 0), rate = (want === 0 || want * this.keySteer < 0 ? 4.5 : 3) * dt;
    this.keySteer += Math.max(-rate, Math.min(rate, want - this.keySteer));
    let gas = this.any(GAS) ? 1 : 0, brake = this.any(BRAKE) ? 1 : 0, steer = this.keySteer, hand = this.keys.has("Space") ? 1 : 0, horn = this.keys.has("KeyH");
    const pads = typeof navigator !== "undefined" && navigator.getGamepads ? navigator.getGamepads() : null;
    if (pads) for (const p of pads) {
      if (!p || !p.connected || p.mapping !== "standard") continue;
      const b = p.buttons, x = p.axes[0] ?? 0, ax = Math.abs(x);
      const s = ax < DEAD ? 0 : Math.sign(x) * ((ax - DEAD) / (1 - DEAD)) ** CURVE;
      const rt = b[7]?.value ?? 0, lt = b[6]?.value ?? 0;
      if (rt > 0.02 || lt > 0.02 || s !== 0 || b[0]?.pressed) this.pad = true;
      gas = Math.max(gas, rt); brake = Math.max(brake, lt);
      if (Math.abs(s) > Math.abs(steer)) steer = s;
      if (b[0]?.pressed) hand = 1;
      if (b[10]?.pressed) horn = true;
      // buttons that switch: on the press, not while held
      if (this.edge(b, 3)) this.next();
      if (this.edge(b, 1)) this.lamps = !this.lamps;
      if (this.edge(b, 4)) this.blink = this.blink < 0 ? 0 : -1;
      if (this.edge(b, 5)) this.blink = this.blink > 0 ? 0 : 1;
      break;
    }
    this.gas = gas; this.brake = brake; this.steer = steer; this.hand = hand; this.horn = horn;
  }
}
