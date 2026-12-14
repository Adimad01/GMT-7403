"""Validation checks for relations and paragraphs (see reports/data_quality_report.md)."""
from __future__ import annotations

import math
import re

from .geo import distance_km, from_geojson
from .lexicon import Lexicon

# text unit -> (dimension, factor to SI: m or m2)
TEXT_UNITS = {
    "km": ("L", 1000), "kilometres": ("L", 1000), "kilometers": ("L", 1000), "kilometre": ("L", 1000), "kilometer": ("L", 1000),
    "m": ("L", 1), "metres": ("L", 1), "meters": ("L", 1), "metre": ("L", 1), "meter": ("L", 1),
    "mi": ("L", 1609.344), "miles": ("L", 1609.344), "mile": ("L", 1609.344),
    "ft": ("L", 0.3048), "feet": ("L", 0.3048), "foot": ("L", 0.3048), "yd": ("L", 0.9144), "yards": ("L", 0.9144),
    "nautical miles": ("L", 1852), "nmi": ("L", 1852),
    "km2": ("A", 1e6), "km²": ("A", 1e6), "sq km": ("A", 1e6), "square kilometres": ("A", 1e6), "square kilometers": ("A", 1e6),
    "square kilometre": ("A", 1e6), "square miles": ("A", 2.58999e6), "square mile": ("A", 2.58999e6), "sq mi": ("A", 2.58999e6),
    "mi2": ("A", 2.58999e6), "mi²": ("A", 2.58999e6), "hectares": ("A", 1e4), "hectare": ("A", 1e4), "ha": ("A", 1e4),
    "acres": ("A", 4046.86), "acre": ("A", 4046.86), "square metres": ("A", 1), "square meters": ("A", 1), "m2": ("A", 1), "m²": ("A", 1),
}
WD_UNITS = {"Q828224": ("L", 1000), "Q11573": ("L", 1), "Q253276": ("L", 1609.344), "Q3710": ("L", 0.3048),
            "Q712226": ("A", 1e6), "Q25343": ("A", 1), "Q232291": ("A", 2.58999e6), "Q35852": ("A", 1e4), "Q81292": ("A", 4046.86),
            "Q174728": ("L", 0.01), "Q11570": ("L", 1)}
WD_PROP_FOR = {"length": "P2043", "area": "P2046", "elevation": "P2044", "height": "P2048", "width": "P2049"}

DIR_AZ = {"north": 0, "northeast": 45, "east": 90, "southeast": 135, "south": 180, "southwest": 225, "west": 270, "northwest": 315}


def to_si(value, unit):
    if value is None or not unit:
        return None, None
    u = TEXT_UNITS.get(unit.lower()) or TEXT_UNITS.get(unit)
    if not u:
        return None, None
    return u[0], value * u[1]


def wikidata_measure_agreement(pred, quantity, ent):
    """Compare a metric attribute with the Wikidata value (warning-level signal)."""
    prop = WD_PROP_FOR.get(pred)
    if not prop or not ent or prop not in ent:
        return None
    dim, si = to_si(quantity.get("value"), quantity.get("unit"))
    if si is None or si == 0:
        return None
    best = None
    for v in ent[prop]:
        u = WD_UNITS.get(v.get("unit") or "")
        if not u or u[0] != dim:
            continue
        w = v["amount"] * u[1]
        if w == 0:
            continue
        ratio = si / w
        if best is None or abs(math.log(ratio)) < abs(math.log(best)):
            best = ratio
    if best is None:
        return None
    return {"ratio_text_to_wikidata": round(best, 3), "agrees_within_15pct": 0.85 <= best <= 1.15}


def _bearing(lon1, lat1, lon2, lat2):
    from pyproj import Geod
    az, _, d = Geod(ellps="WGS84").inv(lon1, lat1, lon2, lat2)
    return (az + 360) % 360, d / 1000


def geometric_agreement(rel, ent_s, ent_o, geom_s, geom_o):
    """Informative check of the textual relation against Wikidata/OSM geometry.
    Never used to reject: the text is the ground truth of this corpus."""
    pred = rel["predicate"]
    def pt(ent, geom):
        if ent and ent.get("P625"):
            c = ent["P625"][0]
            return c["lon"], c["lat"]
        if geom is not None:
            rp = geom.representative_point()
            return rp.x, rp.y
        return None
    ps, po = pt(ent_s, geom_s), pt(ent_o, geom_o)
    if pred.endswith("_of") and pred.split("_")[0] in DIR_AZ and rel.get("qualifier") != "inside_reference":
        if not ps or not po:
            return None
        az, d = _bearing(po[0], po[1], ps[0], ps[1])
        diff = abs((az - DIR_AZ[pred.split("_")[0]] + 180) % 360 - 180)
        return {"check": "bearing_object_to_subject", "azimuth_deg": round(az, 1), "angular_error_deg": round(diff, 1),
                "agrees": diff <= 67.5}
    if pred == "distance" and rel.get("quantity") and rel.get("object"):
        dim, si = to_si(rel["quantity"].get("value"), rel["quantity"].get("unit"))
        if dim != "L" or not ps or not po:
            return None
        _, d = _bearing(po[0], po[1], ps[0], ps[1])
        if d == 0:
            return None
        ratio = (si / 1000) / d
        return {"check": "point_distance_km", "computed_km": round(d, 2), "ratio_text_to_computed": round(ratio, 2),
                "agrees": 0.5 <= ratio <= 2.0}
    if pred in ("within", "part_of") and geom_o is not None and geom_o.geom_type in ("Polygon", "MultiPolygon") and ps:
        d = distance_km(ps[0], ps[1], geom_o)
        return {"check": "subject_point_in_object_polygon", "distance_km": round(d, 3), "agrees": d <= 1.0}
    return None


class Validator:
    def __init__(self, lexicon: Lexicon):
        self.pattern_cat = {p.id: p.category for p in lexicon.patterns}

    def check(self, rel, text, mention_index, ents, entity_osm):
        errors, warnings = [], []
        cat = rel["category"]
        s, o, o2 = rel.get("subject"), rel.get("object"), rel.get("object2")
        q = rel.get("quantity")
        # 1. category: trigger pattern belongs to the category, arguments fit the category
        if self.pattern_cat.get(rel["pattern_id"]) != cat:
            errors.append("category:pattern_not_in_category")
        if cat == "metric":
            if not q or q.get("value") is None or not q.get("unit"):
                errors.append("category:metric_without_number_and_unit")
        if rel.get("failure"):
            errors.append(f"args:{rel['failure']}")
        if not s:
            errors.append("support:implicit_or_missing_subject")
        if not o and not (cat == "metric" and q):
            errors.append("support:missing_object")
        for k, a in (("subject", s), ("object", o), ("object2", o2)):
            if not a:
                continue
            if a["kind"] == "link" and a.get("is_spatial") is not True:
                errors.append(f"category:{k}_not_spatial")
            if a.get("is_spatial") is False:
                errors.append(f"category:{k}_not_spatial")
        # 2. explicit support by the span
        ev = rel["evidence"]
        sent = rel["sentence"]
        for k, a in (("subject", s), ("object", o), ("object2", o2)):
            if a and not (sent["start"] <= a["start"] and a["end"] <= sent["end"]):
                errors.append(f"support:{k}_outside_sentence")
        if text[ev["start"]:ev["end"]] != ev["text"] or not (ev["start"] <= rel["trigger"]["start"] and rel["trigger"]["end"] <= ev["end"]):
            errors.append("support:evidence_span_mismatch")
        if rel.get("subject_source") and "postposed" in rel["subject_source"]:
            warnings.append("support:subject_after_trigger")
        if any(a and a["kind"] in ("coreference", "pronoun") for a in (s, o, o2)):
            warnings.append("support:coreference_argument")
        # 3. entities appear in the text
        for k, a in (("subject", s), ("object", o), ("object2", o2)):
            if a and text[a["start"]:a["end"]] != a["surface"]:
                errors.append(f"text:{k}_offsets_do_not_match_surface")
        if q and q.get("text") and q["text"] not in text:
            errors.append("text:quantity_not_in_text")
        # identity
        ids = [a.get("qid") or a["mention_id"] for a in (s, o, o2) if a]
        if len(ids) != len(set(ids)):
            errors.append("semantic:same_entity_on_both_sides")
        # 4. link coherence (warnings: they qualify the linking, not the textual relation)
        for k, a in (("subject", s), ("object", o), ("object2", o2)):
            if not a:
                continue
            m = mention_index.get(a["mention_id"], {})
            wl = m.get("wikidata_link", {})
            if wl.get("status") == "ambiguous":
                warnings.append(f"link:{k}_wikidata_ambiguous")
            elif wl.get("status") == "unresolved":
                warnings.append(f"link:{k}_wikidata_unresolved")
            osm = entity_osm.get(a.get("qid")) if a.get("qid") else None
            if osm:
                if osm.get("status") == "ambiguous":
                    warnings.append(f"link:{k}_osm_ambiguous")
                coh = osm.get("coherence") or {}
                if coh.get("type_compatible") is False:
                    warnings.append(f"link:{k}_osm_type_mismatch")
                if coh.get("distance_status") in ("warn", "fail"):
                    warnings.append(f"link:{k}_osm_distance_{coh['distance_status']}")
        return errors, warnings


def shingles(text, n=5):
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
