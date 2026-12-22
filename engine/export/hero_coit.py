"""Blender, CPU: Coit Tower for the engine: the script's tower (blender/landmarks/coit_tower.py) and its night lights from the script's night():
eight wide floodlights 15.5 m out and eight narrow ones 21 m out, on poles 6 to 10 m above the hill (from the ground the base would shade
the shaft, and the lidar shows trees up to 20 m round it), lamps in the loggias and the crown, two spots on the door."""
import landmarks_engine as LE
import coit_tower as CT


def build(B):
    LE.engine_mode(windows=False)
    CT.build(B)
    LE.night_lamps(CT.night()["lamps"], "floodlight of Coit Tower")
