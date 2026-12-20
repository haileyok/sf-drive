# Realism comes first

The brief, 2026-12-19, about the Folsom Street shot (shots/c1.png): "extremely... fake", "the resolution just feels low,
this doesn't feel hyper realistic. We need to be focusing on extreme realism visually."

## What makes that shot look fake
1. **Light.** No contact shadows or ambient occlusion: walls, kerbs and window reveals meet without darkening. Shade is one flat grey. (Both done: `src/core/skyField.ts`, see ARCHITECTURE.md.)
2. **Empty street.** No parked cars, trees, poles, wires, bins or people.
3. **Clean surfaces.** Tiled 1K textures on large walls, visible repeats, no dirt, streaks, repairs or edge wear. The tar
   lines on the road are drawn from noise and read as scribbles.
4. **Generic buildings.** Flat boxes with the same windows; no doors, shop fronts, frames or trim with real depth.
5. **Picture.** 1600x900, 4x MSAA only, so fine detail shimmers or blurs. Sky too dark and saturated for the ground's brightness.

## How we work now
One block first, to a standard that holds up next to a photograph. Only then does the method spread over the city.
- **Block:** Hayes Street at Steiner, Alamo Square (about 200 m): Victorians, a hill, park trees and the skyline.
- **Reference:** real photographs, looked at only (never copied into the repo), and a path-traced Blender Cycles render of our own
  scene from the same camera. If the Cycles render looks fake, the models or materials are wrong; if it looks real
  and the game doesn't, the engine is wrong.
- **Light:** bake bounced light and sky occlusion with Cycles for several sun positions and blend them through the day;
  add screen-space occlusion and reflections for whatever moves.
- **Surfaces:** photo scans (CC0, 4K and up) at their true size, layered with dirt, streaks, patches and decals. No noise-drawn cracks.
- **Models:** houses built with real mouldings, bays, sash windows, stoops and doors; no two neighbours alike.
- **Street life:** parked cars, trees with light through the leaves, poles, wires, bins, then people.
- **Picture:** native resolution, temporal anti-aliasing, a film-like tone curve, sky and ground brightness in balance.

## Done means
Side by side with a photo of the same place at the same time of day, at 2560x1440, nothing stands out as computer-made at
first glance; judged by the person it is for, not by us. 60 fps on an RTX 4090 at that size, with lower settings for weaker machines.
