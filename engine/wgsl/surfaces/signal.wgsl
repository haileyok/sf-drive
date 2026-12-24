// Signal lenses that shine by themselves (parts props@i_j with SF_LENSES=card; export/signal_lenses.mjs): every lens of every signal head with a plan, lit
// while that plan says so. Nothing for the CPU to do: the instance word holds the lens's role and its group's timing, env.time is the signal clock (the
// seconds the movers have run, as moves/traffic.ts gets them; its plans' start is in the shift).
// Word (the corners' x has it too, for what is built into far cells): bits 0-2 role (0 red, 1 yellow, 2 green, 3 walk, 4 hand, 5 count), 3-9 the cycle in seconds, 10-19 the shift and 20-29 the green in tenths of a
// second, 30-31 the yellow (3 s and half a second each). With u = (env.time + shift) mod cycle: green while u < green, yellow till green + yellow, red after.
// People on foot: walk in the green, the count in its last m.p[0] seconds, with the hand flashing twice a second (in step with m.p[1] + env.time), the hand
// whenever it isn't green.
fn surface_signal(h: Hit, m: Material) -> Surface {
  var s = surface_pbr(h, m);
  let w = select(h.ix, h.x, h.x != 0u); let role = w & 7u;
  let cycle = max(f32((w >> 3u) & 127u), 1.0); let green = f32((w >> 20u) & 1023u) * 0.1; let yellow = 3.0 + f32(w >> 30u) * 0.5;
  let t = env.time + f32((w >> 10u) & 1023u) * 0.1; let u = t - cycle * floor(t / cycle);
  let g = u < green; let y = !g && u < green + yellow; let count = g && u >= green - m.p[0];
  let flash = (u32(floor((env.time + m.p[1]) * 2.0)) & 1u) == 1u;
  var on = false;
  switch role {
    case 0u: { on = !g && !y; }
    case 1u: { on = y; }
    case 2u: { on = g; }
    case 3u: { on = g && !count; }
    case 4u: { on = !g || (count && flash); }
    case 5u: { on = count; }
    default: { on = false; }
  }
  s.emit = select(vec3f(0.0), s.emit, on);
  return s;
}
