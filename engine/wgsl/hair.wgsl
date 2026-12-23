// Light on one hair: mirrored at the surface, through it, and round inside it (after Marschner et al. 2003 and d'Eon et al. 2011, in the short form that Karis gave for games in
// 2016), and what neighbours pass on. `t`: along the hair. Used by the paths and by the live picture. Needs PI. The mirrored light (white) is kept weak and the
// light that went round inside (the second highlight, the hair's own colour) strong, as on red and blond hair in the sun.
fn hair_gauss(b: f32, x: f32) -> f32 { return exp(-0.5 * x * x / (b * b)) / (2.50662827 * b); }
fn hair_fresnel(c: f32) -> f32 { return 0.0465 + 0.9535 * pow(1.0 - clamp(c, 0.0, 1.0), 5.0); }
fn hair_light(base: vec3f, rough: f32, t: vec3f, v: vec3f, l: vec3f) -> vec3f {
  let sl = clamp(dot(t, l), -1.0, 1.0); let sv = clamp(dot(t, v), -1.0, 1.0); let cd = cos(0.5 * abs(asin(sv) - asin(sl))); let lp = l - t * sl; let vp = v - t * sv; let cp = dot(lp, vp) / sqrt(max(dot(lp, lp) * dot(vp, vp), 1e-6)); let ch = sqrt(clamp(0.5 + 0.5 * cp, 0.0, 1.0));
  let np = 1.19 / cd + 0.36 * cd; let b = rough * rough; var s = vec3f(0.0); let vl = dot(v, l);
  { let a = -0.07; let sa = sin(a); let sh = 2.0 * sa * (cos(a) * ch * sqrt(max(0.0, 1.0 - sv * sv)) + sa * sv); s += vec3f(hair_gauss(max(b, 0.02) * 1.4142 * max(ch, 0.05), sl + sv - sh) * 0.25 * ch * hair_fresnel(sqrt(clamp(0.5 + 0.5 * vl, 0.0, 1.0)))); }
  { let a = 1.0 / np; let h = ch * (1.0 + a * (0.6 - 0.8 * cp)); let f = hair_fresnel(cd * sqrt(max(0.0, 1.0 - h * h))); let tint = pow(max(base, vec3f(1e-3)), vec3f(0.5 * sqrt(max(0.0, 1.0 - h * h * a * a)) / cd)); s += tint * hair_gauss(max(b * 0.5, 0.015), sl + sv - 0.035) * (1.0 - f) * (1.0 - f) * exp(-3.65 * cp - 3.98); }
  { let f = hair_fresnel(cd * 0.5); s += pow(max(base, vec3f(1e-3)), vec3f(1.0 / cd)) * hair_gauss(b * 2.0 + 0.02, sl + sv - 0.14) * (1.0 - f) * (1.0 - f) * f * exp(17.0 * cp - 16.78) * 2.0; }
  let n = normalize(v - t * sv + vec3f(1e-5)); s += sqrt(max(base, vec3f(0.0))) * base * max(0.0, (dot(n, l) + 1.0) * 0.25) / PI * 1.3; return max(s, vec3f(0.0));
}
