"""How far is one picture from another? compare.py a.jpg b.jpg [out.jpg]: mean difference in steps of 255, the same for a blurred copy (light, not grain), and both side by side with the difference."""
import sys
import numpy as np
from PIL import Image, ImageFilter
a, b = (Image.open(p).convert("RGB") for p in sys.argv[1:3]); f = lambda im, r: np.asarray(im.filter(ImageFilter.GaussianBlur(r)) if r else im).astype(np.float32)
for r in (0, 2, 12): d = f(a, r) - f(b, r); print(f"blur {r:2}: mean {np.abs(d).mean():.2f}  bias {d.mean(axis=(0, 1)).round(2)}  p99 {np.percentile(np.abs(d), 99):.0f}")
if len(sys.argv) > 3:
    d = np.clip(np.abs(f(a, 1) - f(b, 1)) * 4, 0, 255).astype(np.uint8); w, h = a.size; o = Image.new("RGB", (w, h * 3 // 2)); o.paste(a.resize((w // 2, h // 2), 1), (0, 0)); o.paste(b.resize((w // 2, h // 2), 1), (w // 2, 0)); o.paste(Image.fromarray(d), (0, h // 2)); o.save(sys.argv[3], quality=92)
