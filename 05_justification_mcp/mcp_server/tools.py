"""Geospatial tools exposed to the LLM through MCP.

The same functions are imported by the graph builder (step 3), so the LLM and the
pipeline compute relations with identical code. Each returns plain JSON so that
every call can be logged as a `common.schema.ToolCall`.
"""
from __future__ import annotations


def geocode(name: str, context: str = "") -> list[dict]:
    """Wikidata / OSM candidates for a place name: [{qid, osm_id, label, type, score}]."""
    raise NotImplementedError


def get_geometry(osm_id: str) -> dict:
    """GeoJSON geometry of an OSM object, from the local cache when present."""
    raise NotImplementedError


def compute_relation(a: str, b: str, family: str) -> dict:
    """Relation between two objects computed from geometry.

    topological -> DE-9IM matrix and RCC-8 label; cardinal -> bearing and sector;
    metric -> distance in km.
    """
    raise NotImplementedError


def compose(r1: str, r2: str, family: str) -> list[str]:
    """Possible relations A-C given A-r1-B and B-r2-C (composition table)."""
    raise NotImplementedError


def check_consistency(graph: dict) -> dict:
    """Path consistency over the graph: {"consistent": bool, "conflicts": [...]}."""
    raise NotImplementedError


TOOLS = [geocode, get_geometry, compute_relation, compose, check_consistency]
