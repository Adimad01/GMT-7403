"""The step contracts round-trip through JSON Lines."""
import sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import read_jsonl, write_jsonl
from common.schema import Edge, Entity, EntityRecord, Span, SpatialIndicator


def test_entity_record_roundtrip():
    rec = EntityRecord(
        paragraph_id="p1", text="Lévis lies south of Quebec City.",
        entities=[Entity(id="e1", mention=Span(0, 5, "Lévis"), entity_type="city")],
        indicators=[SpatialIndicator(id="s1", span=Span(11, 19, "south of"), family="cardinal")])
    with tempfile.TemporaryDirectory() as d:
        write_jsonl(Path(d) / "x.jsonl", [rec])
        back = list(read_jsonl(Path(d) / "x.jsonl"))
    assert back[0]["entities"][0]["mention"]["text"] == "Lévis"
    assert back[0]["indicators"][0]["family"] == "cardinal"


def test_edge_layers():
    e = Edge("Q1", "within", "Q2", "topological", "computed", "consistent")
    assert e.layer == "computed"


if __name__ == "__main__":
    test_entity_record_roundtrip(); test_edge_layers(); print("2/2 passed")
