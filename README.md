# sf-drive

San Francisco from Twin Peaks and Corona Heights to the Financial District, to walk and drive around in, in a browser.
Built with [Babylon.js](https://www.babylonjs.com/), Blender and a lot of public survey data.

![The Painted Ladies on Steiner Street in the afternoon](docs/pictures/painted-ladies.jpg)

| | |
| --- | --- |
| ![Columbus Avenue at night with the Transamerica Pyramid](docs/pictures/columbus-night.jpg) | ![Castro and Market with the theatre](docs/pictures/castro.jpg) |

All pictures are taken in the game, in real time.

## What is there

- **The city as it stands**: ground from USGS lidar, houses with their real footprints and heights, kerbs, trees, crosswalks,
  stop signs and traffic lights from the city's open data, streets from OpenStreetMap, and some landmarks modelled one by one.
  House fronts, shops, yards and what stands around in them are invented.
- **Days and nights** that pass quickly, with fog from the ocean, wet evenings, street lights and lit rooms behind the windows.
- **You**: a girl with orange hair, on foot or in a flat-six coupe.
- **Traffic and people**: cars and buses that obey the lights, cyclists, people on the sidewalks.

It is work in progress.

## A new engine

The city is moving to a renderer of its own, written for this one purpose on WebGPU (`engine/`, Chrome only). So far it draws nine tiles of 256 m round Columbus Avenue, Chinatown and
the Pyramid, with the rest of the city in the distance.
Nothing in it is painted light: sun, sky and some 28,000 lamps light the street by real light transport, with reflections, bounced colour and soft
shadows.

![Her on Columbus Avenue, the coupe at the kerb, the Pyramid down the street](docs/pictures/engine-her.jpg)

| | |
| --- | --- |
| ![Columbus Avenue at Broadway in the afternoon](docs/pictures/engine-day.jpg) | ![The same corner on a wet night](docs/pictures/engine-night.jpg) |
| ![A woman at a café table](docs/pictures/engine-cafe.jpg) | ![Down Columbus in the coupe](docs/pictures/engine-drive.jpg) |

All are live, 5 to 11 ms of an RTX 4090 at 1920 x 1080, of which 1280 x 720 are traced.

One walks (WASD, Shift runs, the mouse looks) and drives (F gets into the red coupe). People bend on the graphics card: clips, bones, skin and the search tree of
each body are worked out there anew in every frame.

The city comes in cells with seven levels of detail. What one sees comes first and coarse, then what is near gets fine; pictures start small, and the card asks for
those it wants sharper.

There are two renderers over the same scene. A path tracer in a compute shader shows how good the block can look; the live picture, a few rays per pixel with
a memory of light in the world and the noise taken out, is measured against it. `engine/CONTRACT.md` says how parts of the scene are written and how
materials are programmed. Eighty cars and a bus or two drive through it; people stand and sit, and will walk. `F` gets you into the coupe.

## Keys

| Key | |
| --- | --- |
| `W A S D`, mouse | move, look |
| `Shift` | faster |
| `F` | get into the car or out of it |
| `Space`, `C`, `R` | hand brake, camera, back onto the road |
| `G` | her or the free camera (`E` and `Q` for up and down) |
| `[` `]` `P` | earlier, later, stop the clock |
| `M`, `H` | sound, hide the text |

## Running it

**The map and the models are not in this repository.** They come to a few gigabytes, and the scripts here make them: `pipeline/` turns
the survey data into tiles, `blender/` builds houses, cars, trees, people and things. That takes hours, a big machine
and a good graphics card. `docs/ARCHITECTURE.md` lists the steps in their order and every file format. Without that data the page has nothing to show.

With the data in `public/data` and `public/assets`:

```sh
npm install
npm run dev
```

It wants a browser with WebGL 2 and a strong graphics card.

## Reading on

- `docs/ARCHITECTURE.md`: how the pieces fit together
- `docs/REALISM.md`: what it is measured against
- `docs/WORKING.md`: what costs time in a browser, and on a Mac
- `docs/CREDITS.md`: where data, textures, sounds and motions come from, with their licences

Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
