"""Geometry helpers: OSM element -> shapely geometry, geodesic-accurate distances."""
from __future__ import annotations

from functools import lru_cache

from pyproj import Transformer
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box, mapping, shape
from shapely.ops import linemerge, polygonize, transform, unary_union

AREA_KEYS = {"building", "landuse", "natural", "leisure", "amenity", "place", "boundary", "area", "historic",
             "tourism", "water", "man_made", "military", "aeroway"}


@lru_cache(maxsize=4096)
def _aeqd(lon: float, lat: float):
    return Transformer.from_crs("EPSG:4326", f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m",
                                always_xy=True).transform


def distance_km(lon: float, lat: float, geom) -> float:
    """Distance (km) from a WGS84 point to a WGS84 geometry, in an azimuthal equidistant
    projection centred on the point (exact for distances measured from the centre)."""
    f = _aeqd(round(lon, 5), round(lat, 5))
    g = transform(f, geom)
    return Point(0, 0).distance(g) / 1000.0


def element_geometry(el: dict):
    """Build a shapely geometry from an Overpass element returned with `out geom`."""
    t = el["type"]
    if t == "node":
        return Point(el["lon"], el["lat"]), "point"
    if t == "way":
        pts = [(p["lon"], p["lat"]) for p in el.get("geometry", []) if p]
        if len(pts) < 2:
            return None, "empty"
        tags = el.get("tags", {})
        closed = pts[0] == pts[-1] and len(pts) >= 4
        if closed and (set(tags) & AREA_KEYS) and tags.get("area") != "no" and "highway" not in tags and "waterway" not in tags:
            return Polygon(pts), "polygon"
        return LineString(pts), "linestring"
    if t == "relation":
        outer, inner, lines = [], [], []
        for m in el.get("members", []):
            if m.get("type") != "way" or not m.get("geometry"):
                if m.get("type") == "node" and "lat" in m:
                    continue
                continue
            pts = [(p["lon"], p["lat"]) for p in m["geometry"] if p]
            if len(pts) < 2:
                continue
            ls = LineString(pts)
            role = m.get("role") or ""
            if role == "inner":
                inner.append(ls)
            elif role in ("outer", "") or role == "main_stream":
                outer.append(ls)
            else:
                lines.append(ls)
        tags = el.get("tags", {})
        rtype = tags.get("type")
        if rtype in ("multipolygon", "boundary") and outer:
            try:
                polys = list(polygonize(linemerge(MultiLineString(outer))))
                if polys:
                    g = unary_union(polys)
                    if inner:
                        holes = list(polygonize(linemerge(MultiLineString(inner))))
                        if holes:
                            g = g.difference(unary_union(holes))
                    if not g.is_valid:
                        g = g.buffer(0)
                    return g, g.geom_type.lower()
            except Exception:
                pass
        allines = outer + lines + inner
        if allines:
            g = linemerge(MultiLineString(allines))
            return g, g.geom_type.lower()
        return None, "empty"
    return None, "empty"


def bbox_geometry(b: dict):
    if not b:
        return None
    return box(b["minlon"], b["minlat"], b["maxlon"], b["maxlat"])


def to_geojson(g):
    return mapping(g) if g is not None else None


def from_geojson(d):
    return shape(d) if d else None
