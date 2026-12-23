// The farthest thing in each square of the picture, in steps of half the size, for wgsl/cull.wgsl. The first step has a power of two of squares each way.
@group(0) @binding(0) var depth: texture_depth_2d;
@group(0) @binding(1) var from_: texture_2d<f32>;
@group(0) @binding(2) var to: texture_storage_2d<r32float, write>;
@compute @workgroup_size(8, 8) fn first(@builtin(global_invocation_id) g: vec3u) {
  let D = textureDimensions(depth); let T = textureDimensions(to); if (any(g.xy >= T)) { return; } let a = g.xy * D / T; let b = max(a + 1u, ((g.xy + 1u) * D + T - 1u) / T); var m = 1.0;
  for (var y = a.y; y < b.y; y++) { for (var x = a.x; x < b.x; x++) { m = min(m, textureLoad(depth, min(vec2u(x, y), D - 1u), 0)); } } textureStore(to, g.xy, vec4f(m, 0.0, 0.0, 0.0));
}
@compute @workgroup_size(8, 8) fn next_(@builtin(global_invocation_id) g: vec3u) {
  let T = textureDimensions(to); if (any(g.xy >= T)) { return; } let D = textureDimensions(from_) - 1u; let a = g.xy * 2u; textureStore(to, g.xy, vec4f(min(min(textureLoad(from_, min(a, D), 0).x, textureLoad(from_, min(a + vec2u(1u, 0u), D), 0).x), min(textureLoad(from_, min(a + vec2u(0u, 1u), D), 0).x, textureLoad(from_, min(a + 1u, D), 0).x)), 0.0, 0.0, 0.0));
}
