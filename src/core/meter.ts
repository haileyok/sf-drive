/** The light meter's picture of the scene, in cells. */
export const METER_W = 48, METER_H = 27;

/** Mean brightness (log2) of the scene in every cell, and its mean colour: red and blue against green (log2). */
export const METER = /* glsl */ `
varying vec2 vUV; uniform sampler2D sceneMap; uniform vec2 cell;
void main() {
  float s = 0.0; vec2 h = vec2(0.0);
  for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) {
    vec3 c = texture2D(sceneMap, vUV + (vec2(float(i), float(j)) - 1.5) * 0.25 * cell).rgb;
    s += log2(clamp(dot(c, vec3(0.2126, 0.7152, 0.0722)), 1e-5, 64.0)); c = max(c, vec3(1e-5));
    h += log2(c.rb / c.g);
  }
  gl_FragColor = vec4(s, h, 16.0) / 16.0;
}`;

/** How bright the cells are, in steps of a quarter of a stop from 2^-17 on. */
export const BINS = 96;

/**
 * The cells sorted by brightness, one pixel for each step: the weight of its cells, what of it counts for the brightness, that times their brightness, what counts for the
 * colour; in a second row their colour. Weighted to the lower middle like a camera.
 * Finding the darkest tenth used to be the work of a single pixel, 25,000 looks at the cells one after the other: that took a big card as long as the smoothing of a whole picture.
 */
export const SORT = /* glsl */ `
varying vec2 vUV; uniform sampler2D cells; uniform float cool;
void main() {
  int k = int(gl_FragCoord.x); bool colour = gl_FragCoord.y > 1.0; vec4 a = vec4(0.0);
  for (int j = 0; j < ${METER_H}; j++) for (int i = 0; i < ${METER_W}; i++) {
    vec3 c = texelFetch(cells, ivec2(i, j), 0).rgb;
    if (clamp(int((c.r + 17.0) * 4.0), 0, ${BINS - 1}) != k) continue;
    vec2 q = (vec2(float(i), float(j)) + 0.5) / vec2(${METER_W}.0, ${METER_H}.0) - vec2(0.5, 0.4); float w = exp(-(q.x * q.x * 5.0 + q.y * q.y * 9.0));
    float sky = smoothstep(1.0, 1.5, c.b - c.g) * min(cool * 2.0, 1.0);  // bluer than any shade: the blue sky, which counts for less and says nothing about the light's colour
    float n = w * (1.0 - 0.6 * sky), m = w * (1.0 - sky);
    a += colour ? vec4(c.gb * m, 0.0, 0.0) : vec4(w, n, c.r * n, m);
  }
  gl_FragColor = a;
}`;

/**
 * One pixel with the exposure, worked out on the graphics card: reading the cells back made the processor wait for the card every few frames.
 * Without the darkest tenth and the brightest 15 %: neither black corners nor lamps, sky and
 * glints should set it. `rule`: exposure for this hour, brightness of a grey street at this hour, how far it may open and close;
 * `ease`: share of the way to go in this frame. Shade under a blue sky is twice as blue as sunlight: eyes and cameras take part of that back, `cool` says
 * how much. What is warm stays warm. Result: exposure, gain for red, gain for blue, mean brightness.
 */
export const EXPOSE = /* glsl */ `
varying vec2 vUV; uniform sampler2D bins; uniform sampler2D last; uniform vec4 rule; uniform float ease; uniform float cool;
void main() {
  float total = 0.0, sum = 0.0, s = 0.0, n = 1e-4, m = 1e-4; vec2 h = vec2(0.0);
  for (int k = 0; k < ${BINS}; k++) total += texelFetch(bins, ivec2(k, 0), 0).r;
  for (int k = 0; k < ${BINS}; k++) {
    vec4 a = texelFetch(bins, ivec2(k, 0), 0);
    float part = a.r > 0.0 ? max(0.0, min(0.85 * total, sum + a.r) - max(0.10 * total, sum)) / a.r : 0.0; // of the steps at both ends only a share
    sum += a.r; n += a.g * part; s += a.b * part; m += a.a * part; h += texelFetch(bins, ivec2(k, 1), 0).rg * part;
  }
  float seen = n > 0.01 ? exp2(s / n) : rule.y;
  float want = rule.x * clamp(pow(rule.y / max(seen, 1e-5), 0.72), rule.w, rule.z); vec4 was = texelFetch(last, ivec2(0), 0); float had = was.r;
  float blue = cool * max(0.0, (h.y - h.x) / m + 0.1); vec2 gain = exp2(vec2(0.5, -0.5) * min(blue, 1.0));
  bool on = had > 0.0 && had < 1e6;
  gl_FragColor = vec4(on ? mix(had, want, ease) : want, on ? mix(was.gb, gain, ease) : gain, on ? mix(was.a, seen, max(ease, 0.3)) : seen);
}`;
