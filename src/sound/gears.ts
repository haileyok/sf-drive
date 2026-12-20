import { clamp } from "./desk";

const RATIOS = [3.91, 2.29, 1.65, 1.3, 1.08, 0.88, 0.71], BACK = 3.55, TURNS = (3.44 * 9.549) / 0.345, IDLE = 860, MOST = 7250;

/**
 * What the engine does for the ear. The car's own gearbox (carPhysics.ts) changes up at 7300 a minute and never before, so half throttle through the city would scream in first.
 * Here the box reads the driver: whoever keeps the foot down gets every rev, whoever lifts gets a higher gear; braking brings the gears back one by one, with a blip.
 */
export class Gears {
  rpm = IDLE;
  /** how hard the engine pulls, 0 (pushed along by the wheels) to 1 */
  load = 0.15;
  /** -1 = reverse */
  gear = 1;
  /** in this step: 1 went up, -1 went down, 0 neither; how hard it pulled then */
  changed = 0; pulled = 0;
  /** in this step the foot came off at high revs: how high, 0..1 */
  lifted = 0;
  /** how much the driver has asked for lately, 0..1 */
  mood = 0;
  private away = 0; private between = 0; private held = 0; private foot = 0; private time = 0;

  reset(): void { this.rpm = IDLE; this.load = 0.15; this.gear = 1; this.mood = this.away = this.between = this.held = this.foot = 0; }

  /** turns a minute that a gear asks for at speed v */
  private asks(gear: number, v: number): number { return v * TURNS * (gear < 0 ? BACK : RATIOS[gear - 1]); }

  step(dt: number, u: number, gas: number, brake: number, hand: boolean, air: boolean): void {
    const v = Math.abs(u);
    this.changed = this.lifted = 0;
    this.time += dt;
    // backwards the brake pedal drives, and the other one brakes
    if (this.gear > 0 ? u < -0.4 || (brake > 0 && gas === 0 && u < 0.25) : u > 0.3 || (gas > 0 && v < 0.5)) { this.gear = this.gear > 0 ? -1 : 1; this.away = 0.12; }
    const back = this.gear < 0, foot = back ? (u < 0.3 ? brake * 0.5 : 0) : u < -0.3 ? 0 : gas, stops = back ? gas : brake;
    if (this.foot > 0.5 && foot < 0.15 && this.rpm > 3300) this.lifted = clamp((this.rpm - 3000) / 3800, 0.1, 1);
    this.foot = foot;
    this.mood += (foot - this.mood) * Math.min(1, dt / (foot > this.mood ? 1.5 : foot > 0 ? 4 : 2.6));
    this.held = foot > 0.75 ? this.held + dt : 0;
    this.away = Math.max(0, this.away - dt);
    this.between += dt;
    if (!back && !air && this.away <= 0 && this.between > 0.42) {
      const now = this.asks(this.gear, v), lower = this.gear > 1 ? this.asks(this.gear - 1, v) : 1e9;
      let to = this.gear;
      if (now > 2450 + (MOST - 2500) * this.mood ** 0.85 && this.gear < 7 && !(stops > 0) && !hand) to++;
      else if (stops > 0 ? now < 1750 + 1500 * this.mood && lower < 5200 : now < 1180 + 500 * this.mood) to--;
      else if (this.held > 0.4 && now < 2300 + 1500 * this.mood && lower < 3600 + 2200 * this.mood) to--;
      if (to !== this.gear && to > 0) { this.changed = to > this.gear ? 1 : -1; this.pulled = this.load; this.gear = to; this.away = to > 0 && this.changed > 0 ? 0.11 : 0.2; this.between = 0; }
    }
    // the clutch slips until the wheels have caught up with the engine
    const asked = this.asks(this.gear, v), free = IDLE + (this.gear < 2 ? foot * 1350 : 0) + (air ? foot * 1800 : 0);
    const want = Math.min(MOST + 120, Math.max(asked, free));
    const quick = this.away > 0 ? 20 : want > this.rpm ? (asked > free ? 17 : 6) : asked > free ? 17 : 3.4;
    this.rpm += (want - this.rpm) * Math.min(1, dt * quick);
    // changing up the spark is cut for a moment; changing down it blips
    const pull = this.away > 0 ? (this.gear < 0 ? 0.2 : this.rpm > want ? 0.03 : 0.45) : foot > 0 ? foot * (0.8 + 0.2 * this.mood) : asked < 1000 ? 0.16 : 0;
    this.load += (pull - this.load) * Math.min(1, dt * (pull > this.load ? 16 : 22));
  }

  /** an engine that only idles is never quite even */
  get heard(): number { return this.rpm + (this.rpm < 1100 ? 9 * Math.sin(this.time * 5.1) + 7 * Math.sin(this.time * 13.7 + 1) : 0); }
}
