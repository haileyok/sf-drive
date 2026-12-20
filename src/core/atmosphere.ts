/**
 * Physical sky model (after Hillaire 2020): Rayleigh, Mie and ozone with a multiple-scattering table.
 * The two tables lie ready in atmosphere.bin (tools/atmosphere.mjs writes it from the code below, run that after a change here); the GPU uses them for the
 * sky, the CPU for ambient light and sun colour.
 * Lengths are kilometres. Radiance is per unit of sun irradiance at the top of the atmosphere.
 */
export const RB = 6360;
export const RT = 6460;
/**
 * Rayleigh scattering and ozone for red, green and blue. These are no single wavelengths: with 680, 550 and 440 nm, as most games have it, the red
 * escapes the ozone, which swallows orange, and every dusk turns magenta. They are fitted to the same model worked out with 48 wavelengths and the
 * eye's own curves (tools/skyspectrum.py): sun, zenith, horizon and the light on the ground are within a tenth of a stop of it from noon to nightfall.
 */
const RAY = [7.118e-3, 14.26e-3, 32.73e-3];
const MIE_S = 3.996e-3;
const MIE_E = 4.44e-3;
const OZO = [2.511e-3, 1.747e-3, 0];
/** Fine haze, as many times the cleanest air there is: a clear day by the sea (optical depth 0.03). It takes more of the blue, which is what makes a sunset orange. */
const FINE = [5.09, 6.09, 8.07];
export const MIE_G = 0.78;
const HR = 8;
const HM = 1.2;
const H = Math.sqrt(RT * RT - RB * RB);

type V3 = [number, number, number];

export const TW = 256;
export const TH = 64;
export const MW = 32;
export const MH = 32;

const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));

export class AtmosphereModel {
  /** RGBA float tables, ready to be uploaded. */
  readonly transmittance = new Float32Array(TW * TH * 4);
  readonly multi = new Float32Array(MW * MH * 4);
  /** Scales the haze; 1 = a clear Californian day. */
  readonly mie: number;
  /** `ready`: both tables, three numbers per cell, for the clear day. Without it they are worked out here, which takes seconds where the browser compiles nothing. */
  constructor(mie = 1, ready: Float32Array | null = null) {
    this.mie = mie;
    if (ready?.length === (TW * TH + MW * MH) * 3 && mie === 1) {
      let i = 0;
      for (const t of [this.transmittance, this.multi]) for (let k = 0; k < t.length; k += 4, i += 3) { t[k] = ready[i]; t[k + 1] = ready[i + 1]; t[k + 2] = ready[i + 2]; t[k + 3] = 1; }
      return;
    }
    this.buildTransmittance();
    this.buildMulti();
  }

  private medium(h: number, ext: V3, sca: V3): number {
    const r = Math.exp(-h / HR);
    const m = Math.exp(-h / HM) * this.mie;
    const o = Math.max(0, 1 - Math.abs(h - 25) / 15);
    for (let c = 0; c < 3; c++) {
      sca[c] = RAY[c] * r;
      ext[c] = RAY[c] * r + MIE_E * m * FINE[c] + OZO[c] * o;
    }
    return MIE_S * m;
  }

  private buildTransmittance() {
    const e: V3 = [0, 0, 0], s: V3 = [0, 0, 0];
    for (let y = 0; y < TH; y++)
      for (let x = 0; x < TW; x++) {
        const rho = (H * y) / (TH - 1);
        const r = Math.sqrt(rho * rho + RB * RB);
        const dMin = RT - r, dMax = rho + H;
        const d = dMin + (dMax - dMin) * (x / (TW - 1));
        const mu = d === 0 ? 1 : clamp((H * H - rho * rho - d * d) / (2 * r * d), -1, 1);
        const N = 40;
        const od: V3 = [0, 0, 0];
        for (let i = 0; i < N; i++) {
          const t = (d * (i + 0.5)) / N;
          const rr = Math.sqrt(r * r + t * t + 2 * r * mu * t);
          this.medium(rr - RB, e, s);
          for (let c = 0; c < 3; c++) od[c] += (e[c] * d) / N;
        }
        const k = (y * TW + x) * 4;
        for (let c = 0; c < 3; c++) this.transmittance[k + c] = Math.exp(-od[c]);
        this.transmittance[k + 3] = 1;
      }
  }

  /** Transmittance from radius r towards zenith cosine mu to space, 0 when the planet is in the way. */
  sunTransmittance(r: number, mu: number, out: V3): V3 {
    const horizon = -Math.sqrt(Math.max(0, 1 - (RB / r) ** 2));
    const vis = clamp((mu - horizon + 0.0047) / 0.0094, 0, 1);
    if (vis === 0) return (out[0] = out[1] = out[2] = 0), out;
    const rho = Math.sqrt(Math.max(0, r * r - RB * RB));
    const d = Math.max(0, -r * mu + Math.sqrt(Math.max(0, r * r * (mu * mu - 1) + RT * RT)));
    const u = clamp((d - (RT - r)) / (rho + H - (RT - r)), 0, 1) * (TW - 1);
    const v = clamp(rho / H, 0, 1) * (TH - 1);
    this.bilinear(this.transmittance, TW, TH, u, v, out);
    for (let c = 0; c < 3; c++) out[c] *= vis;
    return out;
  }

  private bilinear(t: Float32Array, w: number, h: number, u: number, v: number, out: V3) {
    const x = Math.min(w - 2, Math.floor(u)), y = Math.min(h - 2, Math.floor(v));
    const a = u - x, b = v - y;
    for (let c = 0; c < 3; c++) {
      const at = (i: number, j: number) => t[((y + j) * w + x + i) * 4 + c];
      out[c] = (at(0, 0) * (1 - a) + at(1, 0) * a) * (1 - b) + (at(0, 1) * (1 - a) + at(1, 1) * a) * b;
    }
  }

  private buildMulti() {
    const e: V3 = [0, 0, 0], s: V3 = [0, 0, 0], ts: V3 = [0, 0, 0];
    const D = 8;
    for (let y = 0; y < MH; y++)
      for (let x = 0; x < MW; x++) {
        const muS = (x / (MW - 1)) * 2 - 1;
        const r = RB + 0.001 + (RT - RB - 0.002) * (y / (MH - 1));
        const sinS = Math.sqrt(Math.max(0, 1 - muS * muS));
        const L: V3 = [0, 0, 0], F: V3 = [0, 0, 0];
        for (let i = 0; i < D; i++)
          for (let j = 0; j < D; j++) {
            const th = Math.acos(1 - (2 * (i + 0.5)) / D), ph = (2 * Math.PI * (j + 0.5)) / D;
            const dy = Math.cos(th), dx = Math.sin(th) * Math.cos(ph), dz = Math.sin(th) * Math.sin(ph);
            const hit = this.groundHit(r, dy);
            const tMax = hit > 0 ? hit : this.topHit(r, dy);
            const N = 20;
            const T: V3 = [1, 1, 1];
            const dt = tMax / N;
            for (let k = 0; k < N; k++) {
              const t = dt * (k + 0.5);
              const px = dx * t, py = r + dy * t, pz = dz * t;
              const rr = Math.sqrt(px * px + py * py + pz * pz);
              const mu = (px * sinS + py * muS) / rr;
              const m = this.medium(rr - RB, e, s);
              this.sunTransmittance(rr, mu, ts);
              for (let c = 0; c < 3; c++) {
                const sc = s[c] + m * FINE[c], st = Math.exp(-e[c] * dt), ie = (1 - st) / e[c];
                L[c] += T[c] * sc * ts[c] * ie * (1 / (4 * Math.PI));
                F[c] += T[c] * sc * ie;
                T[c] *= st;
              }
            }
            if (hit > 0) {
              const px = dx * tMax, py = r + dy * tMax, mu = (px * sinS + py * muS) / RB;
              this.sunTransmittance(RB, mu, ts);
              for (let c = 0; c < 3; c++) L[c] += (T[c] * ts[c] * Math.max(0, mu) * 0.25) / Math.PI;
            }
          }
        const k = (y * MW + x) * 4;
        for (let c = 0; c < 3; c++) this.multi[k + c] = L[c] / (D * D) / (1 - F[c] / (D * D));
        this.multi[k + 3] = 1;
      }
  }

  private topHit(r: number, mu: number) {
    return -r * mu + Math.sqrt(Math.max(0, r * r * (mu * mu - 1) + RT * RT));
  }
  private groundHit(r: number, mu: number) {
    const q = r * r * (mu * mu - 1) + RB * RB;
    return q < 0 || mu >= 0 ? -1 : -r * mu - Math.sqrt(q);
  }

  /** Radiance of the clear sky at ground level; dir and sun are unit vectors with y up. */
  radiance(dx: number, dy: number, dz: number, sx: number, sy: number, sz: number, out: V3, steps = 14): V3 {
    const r = RB + 0.12;
    const mu = Math.max(dy, 0.002);
    const tMax = this.topHit(r, mu);
    const cosT = dx * sx + dy * sy + dz * sz;
    const pr = (3 / (16 * Math.PI)) * (1 + cosT * cosT);
    const g = MIE_G;
    const pm = ((3 / (8 * Math.PI)) * ((1 - g * g) * (1 + cosT * cosT))) / ((2 + g * g) * Math.pow(1 + g * g - 2 * g * cosT, 1.5));
    const e: V3 = [0, 0, 0], s: V3 = [0, 0, 0], ts: V3 = [0, 0, 0], ms: V3 = [0, 0, 0];
    const T: V3 = [1, 1, 1];
    out[0] = out[1] = out[2] = 0;
    let prev = 0;
    for (let i = 0; i < steps; i++) {
      const t1 = tMax * ((i + 1) / steps) ** 2;
      const dt = t1 - prev, t = (t1 + prev) / 2;
      prev = t1;
      const px = dx * t, py = r + mu * t, pz = dz * t;
      const rr = Math.sqrt(px * px + py * py + pz * pz);
      const muS = (px * sx + py * sy + pz * sz) / rr;
      const m = this.medium(rr - RB, e, s);
      this.sunTransmittance(rr, muS, ts);
      this.bilinear(this.multi, MW, MH, clamp(muS * 0.5 + 0.5, 0, 1) * (MW - 1), clamp((rr - RB) / (RT - RB), 0, 1) * (MH - 1), ms);
      for (let c = 0; c < 3; c++) {
        const S = ts[c] * (s[c] * pr + m * FINE[c] * pm) + ms[c] * (s[c] + m * FINE[c]);
        const st = Math.exp(-e[c] * dt);
        out[c] += (T[c] * S * (1 - st)) / e[c];
        T[c] *= st;
      }
    }
    return out;
  }
}

/** GLSL twins of the functions above. Needs samplers `transLut` and `multiLut`. */
export const ATMO_GLSL = /* glsl */ `
const float RB = ${RB}.0; const float RT = ${RT}.0; const float HH = ${H.toFixed(6)};
uniform sampler2D transLut; uniform sampler2D multiLut;
vec3 sunTrans(float r, float mu) {
  float horizon = -sqrt(max(0.0, 1.0 - (RB / r) * (RB / r)));
  float vis = clamp((mu - horizon + 0.0047) / 0.0094, 0.0, 1.0);
  float rho = sqrt(max(0.0, r * r - RB * RB));
  float d = max(0.0, -r * mu + sqrt(max(0.0, r * r * (mu * mu - 1.0) + RT * RT)));
  vec2 uv = vec2((d - (RT - r)) / (rho + HH - (RT - r)), rho / HH);
  uv = (clamp(uv, 0.0, 1.0) * vec2(${TW - 1}.0, ${TH - 1}.0) + 0.5) / vec2(${TW}.0, ${TH}.0);
  return texture2D(transLut, uv).rgb * vis;
}
vec3 multiScat(float h, float muS) {
  vec2 uv = (clamp(vec2(muS * 0.5 + 0.5, h / (RT - RB)), 0.0, 1.0) * ${MW - 1}.0 + 0.5) / ${MW}.0;
  return texture2D(multiLut, uv).rgb;
}
void medium(float h, float mieK, out vec3 rayS, out vec3 mieS, out vec3 ext) {
  float r = exp(-h / ${HR}.0), m = exp(-h / ${HM}) * mieK, o = max(0.0, 1.0 - abs(h - 25.0) / 15.0);
  rayS = vec3(${RAY.join(", ")}) * r;
  vec3 fine = vec3(${FINE.map((v) => v.toFixed(3)).join(", ")}) * m;
  mieS = ${MIE_S} * fine;
  ext = rayS + ${MIE_E} * fine + vec3(${OZO.map((v) => v.toFixed(6)).join(", ")}) * o;
}
vec3 skyScatter(vec3 dir, vec3 sun, float mieK) {
  float r = RB + 0.12, mu = max(dir.y, 0.002);
  float tMax = -r * mu + sqrt(max(0.0, r * r * (mu * mu - 1.0) + RT * RT));
  float c = dot(dir, sun);
  float pr = 0.0596831 * (1.0 + c * c);
  const float g = ${MIE_G};
  float pm = 0.1193662 * ((1.0 - g * g) * (1.0 + c * c)) / ((2.0 + g * g) * pow(1.0 + g * g - 2.0 * g * c, 1.5));
  vec3 T = vec3(1.0), L = vec3(0.0);
  float prev = 0.0;
  for (int i = 0; i < 32; i++) {
    float f = float(i + 1) / 32.0, t1 = tMax * f * f, dt = t1 - prev, t = 0.5 * (t1 + prev);
    prev = t1;
    vec3 p = vec3(dir.x * t, r + mu * t, dir.z * t);
    float rr = length(p), muS = dot(p, sun) / rr;
    vec3 rs, ex, ms;
    medium(rr - RB, mieK, rs, ms, ex);
    vec3 S = sunTrans(rr, muS) * (rs * pr + ms * pm) + multiScat(rr - RB, muS) * (rs + ms);
    vec3 st = exp(-ex * dt);
    L += T * S * (1.0 - st) / ex;
    T *= st;
  }
  return L;
}`;
