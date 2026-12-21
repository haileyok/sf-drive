"""Small copies of a person's pictures for the first moments of the game: small.py <person> <folder> -> <picture>.s.webp beside each. Half as wide as the picture itself (the eyes a quarter): from 3 m the card takes no finer one anyway."""
import sys, os
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
name, at = sys.argv[1:3]; total = 0
for f, by, q in ((f"{name}_skin_c", 2, 84), (f"{name}_skin_n", 2, 90), (f"{name}_skin_m", 2, 84), (f"{name}_cloth_c", 2, 86), (f"{name}_cloth_n", 2, 86), ("hair", 2, 84), (f"{name}_eye", 4, 84), (f"{name}_eye_h", 4, 84)):
    im = Image.open(f"{at}/{f}.webp").convert("RGB"); small = im.resize((im.width // by, im.height // by), Image.BOX); to = f"{at}/{f}.s.webp"; small.save(to, quality=q, method=6); size = os.path.getsize(to); total += size
    print("%-16s %s %4d kB, off by %.1f of 255" % (f, small.size, size / 1e3, np.abs(np.asarray(Image.open(to), float) - np.asarray(small, float)).mean()))
print("%.2f MB" % (total / 1e6))
