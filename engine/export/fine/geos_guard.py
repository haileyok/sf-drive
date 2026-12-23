"""Overlays that GEOS can't stop: imported (before anything uses them) by the fine build's scripts and the modules that cut the ground, it puts
a guard round every set operation of shapely, the functions (difference, intersection, union, symmetric_difference, union_all and its alias
unary_union, intersection_all) and the geometries' own methods (a.difference(b), a & b ...). Where GEOS gives up (a TopologyException: a
non-noded intersection between two nearly equal edges, a side location conflict) the same operation is tried again on its inputs laid on a
grid of 0.1 mm and made valid, with the overlay itself on that grid, then the same at 1 mm; only if that fails too does the error stand.
Each retry says so on stderr, once per operation and grid, with where it happened.

  import geos_guard  # noqa: F401
"""
from __future__ import annotations

import inspect
import sys
import traceback

import shapely
from shapely.errors import GEOSException
from shapely.geometry.base import BaseGeometry

GRIDS = (1e-4, 1e-3)                    # m: 0.1 mm, then 1 mm
_said: set = set()


def _fixed(g, grid):
    """g (a geometry, an array of them or a list) on the grid and valid."""
    try:
        return shapely.make_valid(shapely.set_precision(g, grid))
    except GEOSException:
        return shapely.set_precision(shapely.make_valid(g), grid)


def _say(name, grid):
    st = [f for f in traceback.extract_stack() if not f.filename.endswith("geos_guard.py") and "/shapely/" not in f.filename]
    f = st[-1]
    key = (name, grid, f.filename, f.lineno)
    if key not in _said:
        _said.add(key)
        print(f"geos_guard: {name} again on a grid of {grid * 1000:g} mm ({f.filename.rsplit('/', 1)[-1]}:{f.lineno})", file=sys.stderr, flush=True)


def _guard(name, op, n_geoms):
    takes_grid = "grid_size" in inspect.signature(op).parameters

    def guarded(*args, **kw):
        try:
            return op(*args, **kw)
        except GEOSException:
            err = sys.exc_info()[1]
        for grid in GRIDS:
            a = list(args)
            try:
                for k in range(min(n_geoms, len(a))):
                    a[k] = _fixed(a[k], grid)
                kw2 = dict(kw, grid_size=grid) if takes_grid else kw
                r = op(*a, **kw2)
            except GEOSException as e:
                err = e
                continue
            _say(name, grid)
            return r
        raise err

    guarded.__name__ = guarded.__qualname__ = name
    guarded.__doc__ = op.__doc__
    guarded.unguarded = op
    return guarded


if not getattr(shapely, "_geos_guarded", False):
    shapely._geos_guarded = True
    for name, n in (("difference", 2), ("intersection", 2), ("union", 2), ("symmetric_difference", 2), ("union_all", 1), ("intersection_all", 1)):
        setattr(shapely, name, _guard(name, getattr(shapely, name), n))
    shapely.unary_union = shapely.union_all

    def _method(name):
        def m(self, other, grid_size=None):
            return getattr(shapely, name)(self, other, grid_size=grid_size)
        m.__name__ = name
        return m

    for name in ("difference", "intersection", "union", "symmetric_difference"):
        setattr(BaseGeometry, name, _method(name))
