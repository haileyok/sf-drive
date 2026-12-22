// Makes the smaller steps of a square picture and packs them all into BC7 blocks (bc7enc, Richard Geldreich, MIT or public domain).
// texpack <in.rgba> <size> <color|cutout|detail|linear> <out.bc7>      built by build.sh, called by textures.py
#include "bc7enc.h"
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
using std::vector;
static float lin[256];
static uint8_t srgb(float v) { v = v <= 0.0031308f ? v * 12.92f : 1.055f * powf(v, 1 / 2.4f) - 0.055f; return (uint8_t)std::clamp(v * 255 + 0.5f, 0.f, 255.f); }
static uint8_t unorm(float v) { return (uint8_t)std::clamp(v * 255 + 0.5f, 0.f, 255.f); }

int main(int argc, char** argv) {
  if (argc < 5) return 2;
  const int size = atoi(argv[2]); const std::string use = argv[3];
  const bool colour = use == "color" || use == "cutout", cut = use == "cutout", detail = use == "detail";
  for (int i = 0; i < 256; i++) { float v = i / 255.f; lin[i] = v <= 0.04045f ? v / 12.92f : powf((v + 0.055f) / 1.055f, 2.4f); }
  vector<uint8_t> px((size_t)size * size * 4);
  FILE* f = fopen(argv[1], "rb"); if (!f || fread(px.data(), 1, px.size(), f) != px.size()) return 3; fclose(f);
  bc7enc_compress_block_init();
  bc7enc_compress_block_params p; bc7enc_compress_block_params_init(&p);
  if (colour) bc7enc_compress_block_params_init_perceptual_weights(&p); else bc7enc_compress_block_params_init_linear_weights(&p);
  p.m_uber_level = size >= 2048 ? 0 : 1; p.m_max_partitions = size >= 2048 ? 16 : 48;
  vector<float> cur((size_t)size * size * 4);                // colour as light, the rest as it is
  for (size_t i = 0; i < px.size(); i += 4) for (int c = 0; c < 4; c++) cur[i + c] = colour && c < 3 ? lin[px[i + c]] : px[i + c] / 255.f;
  double cover0 = 0; if (cut) { for (size_t i = 3; i < cur.size(); i += 4) cover0 += cur[i] > 0.5f; cover0 /= (double)size * size; }
  FILE* o = fopen(argv[4], "wb"); if (!o) return 4;
  for (int s = size; s >= 1; s >>= 1) {
    if (s != size) {
      vector<float> next((size_t)s * s * 4);
      for (int y = 0; y < s; y++) for (int x = 0; x < s; x++) {
        float sum[4] = {0, 0, 0, 0}, w = 0, vx = 0, vy = 0, vz = 0;
        for (int k = 0; k < 4; k++) {
          const float* q = &cur[((size_t)(y * 2 + (k >> 1)) * (s * 2) + x * 2 + (k & 1)) * 4]; const float a = cut ? std::max(q[3], 1e-3f) : 1.f;
          if (detail) { const float nx = q[0] * 2 - 1, ny = q[1] * 2 - 1; vx += nx; vy += ny; vz += sqrtf(std::max(0.f, 1 - nx * nx - ny * ny)); const float r2 = q[2] * q[2]; sum[2] += r2 * r2; }
          else sum[2] += q[2] * a;
          sum[0] += q[0] * a; sum[1] += q[1] * a; sum[3] += q[3]; w += a;
        }
        float* d = &next[((size_t)y * s + x) * 4];
        d[0] = sum[0] / w; d[1] = sum[1] / w; d[2] = sum[2] / w; d[3] = sum[3] / 4;
        if (detail) {                                        // bumps too small to see make the surface rougher (Toksvig)
          const float len = std::max(1e-3f, sqrtf(vx * vx + vy * vy + vz * vz) / 4); d[0] = vx / 4 / len * 0.5f + 0.5f; d[1] = vy / 4 / len * 0.5f + 0.5f;
          const float var = std::min(0.2f, (1 - len) / len); d[2] = powf(std::min(1.f, d[2] + 2 * var * 0.5f), 0.25f);
        }
      }
      cur.swap(next);
    }
    float gain = 1;                                          // leaves keep the area they cover, however small the step
    if (cut && s != size && s >= 4) {
      float lo = 0.25f, hi = 4;
      for (int k = 0; k < 12; k++) { gain = (lo + hi) / 2; double c = 0; for (size_t i = 3; i < cur.size(); i += 4) c += cur[i] * gain > 0.5f; c /= (double)s * s; if (c > cover0) hi = gain; else lo = gain; }
    }
    const int b = std::max(1, s / 4);
    vector<uint8_t> out((size_t)b * b * 16);
    for (int by = 0; by < b; by++) for (int bx = 0; bx < b; bx++) {
      uint8_t blk[64];
      for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) {
        const float* q = &cur[((size_t)std::min(by * 4 + y, s - 1) * s + std::min(bx * 4 + x, s - 1)) * 4]; uint8_t* d = blk + (y * 4 + x) * 4;
        for (int c = 0; c < 3; c++) d[c] = colour ? srgb(q[c]) : unorm(q[c]);
        d[3] = unorm(cut ? q[3] * gain : q[3]);
      }
      bc7enc_compress_block(&out[((size_t)by * b + bx) * 16], blk, &p);
    }
    fwrite(out.data(), 1, out.size(), o);
  }
  fclose(o); return 0;
}
