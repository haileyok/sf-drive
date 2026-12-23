# sf-drive

San Francisco from Twin Peaks and Corona Heights to the Financial District, to walk and drive around in, in a browser.
Drawn by an engine of its own, written for this in TypeScript and WGSL on WebGPU (Chrome), and built with Blender and a lot of public survey data.

![Columbus Avenue in the afternoon, the coupe at the kerb and the Pyramid down the street](docs/pictures/columbus-day.jpg)

| | |
| --- | --- |
| ![The same corner at night](docs/pictures/columbus-night.jpg) | ![The Painted Ladies on Steiner Street in the evening](docs/pictures/painted-ladies.jpg) |
| ![Castro Street with the theatre](docs/pictures/castro.jpg) | ![Mission Dolores](docs/pictures/mission-dolores.jpg) |

![The city at night from Twin Peaks](docs/pictures/twin-peaks-night.jpg)

All pictures are taken in the game, in real time.

## What is there

- **The city as it stands**: ground from USGS lidar, houses with their real footprints and heights, kerbs, trees, crosswalks,
  stop signs and traffic lights from the city's open data, streets from OpenStreetMap, and some landmarks modelled one by one.
  House fronts, shops, yards and what stands around in them are invented.
- **Days and nights** with real light: sun, sky and some 180,000 lamps light the streets, with bounced colour, reflections and soft shadows.
- **You**: a girl with orange hair, on foot or in a flat-six coupe.
- **Traffic and people**: cars and buses that obey the lights, people on the sidewalks.

It is work in progress.

## The engine

`engine/` uses no game library. The map is 529 tiles of 256 m, each in cells with seven levels of detail that come over the line as one gets near, what one sees first.
Every pixel is drawn on the graphics card without the processor's help; rays only bring light: a few a pixel, a memory of light in the world, and the noise taken out over time.
A path tracer over the same scene shows how good a picture could look, and the live one is measured against it. People bend on the card, too: clips, bones and skin are worked out
there anew in every frame. On an RTX 4090 a picture takes 5 to 12 ms at 1600 x 900.

`engine/CONTRACT.md` says how parts of the scene are written and how materials are programmed.

**The first version** ran on [Babylon.js](https://www.babylonjs.com/) and WebGL 2. It is still in `src/`, and the new engine's exporters use some of its modules (house fronts, the network of
lanes), but nothing of Babylon.js.

## Keys

| Key | |
| --- | --- |
| `W A S D`, mouse | walk, look |
| `Shift` | run |
| `F` | get into the car or out of it |
| `Space`, `C`, `L`, `Q` `E` | in the car: hand brake, camera, lamps, blinkers |
| `V` | her or the free camera (`E` and `Q` for up and down) |
| mouse wheel | earlier or later in the day |
| `T` | places to go to |
| `M` | sound |

## Running it

**The map and the models are not in this repository.** They come to more than a hundred gigabytes, and the scripts here make them: `pipeline/` turns
the survey data into tiles, `blender/` builds houses, cars, trees, people and things. That takes hours, a big machine
and a good graphics card. `docs/ARCHITECTURE.md` lists the steps in their order and every file format. Without that data the page has nothing to show.

`engine/export/` then writes that as parts of the engine's scene, and `engine/tools/map.mjs` builds the city from them, tile by tile. The page itself:

```sh
npm install
npx vite -c engine/vite.config.ts
```

It wants Chrome and a strong graphics card. `npm run dev` starts the first version (its data go into `public/data` and `public/assets`).

## Reading on

- `engine/CONTRACT.md`: the engine's scene, parts and materials
- `docs/ARCHITECTURE.md`: how the data are made, and how the first version fits together
- `docs/REALISM.md`: what it is measured against
- `docs/WORKING.md`: what cost time in the first version, in a browser and on a Mac
- `docs/CREDITS.md`: where data, textures, sounds and motions come from, with their licences

Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
