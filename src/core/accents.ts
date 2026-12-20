/**
 * How bright the things that shine at night are, on one scale. The road under a street lamp gets about 25 lux and that is LAMP_E * 25 / 32 = 0.08
 * here (cityLight.ts), so one lux is 0.0031 and one candela per square metre of something that shines by itself is 0.01. By day the sun stands a
 * hundred times too low on that scale, or day and night wouldn't fit in one picture: everything here counts for the night and fades in with it.
 *
 * Real values: a shop 300 to 1000 lux, a living room 50 to 150, an office 300 to 500, a sign or a billboard with lamps 200 to 500; a traffic light
 * 3000 to 10000 cd/m2 seen head on, a tail lamp 1000, a brake lamp 5000, the lens of an LED street lamp above 100000, a headlight more than that.
 * What is brighter than 100 comes out white anyway; how far its glare reaches is up to post.ts.
 */
export const NIGHT = {
  /** times what a shop has by day */
  shop: 4.5,
  home: 1.8,
  office: 2,
  sign: 4.5,
  billboard: 1.0,
  /** porch lamps, neon, vending machines, strings of lights */
  item: 7,
  /** lenses, radiance at night */
  streetLamp: 160, signal: 16, tail: 12, head: 14,
  /** a headlight seen head on: so many times brighter than from the side */
  beam: 14,
  /** candela of a car's two headlights together (32,000 with dipped beams), of its tail lamps and of its brake lamps, in units of this scale times a square metre */
  headlight: 100, tailLight: 0.035, brakeLight: 0.25,
};
