"""Data contracts shared by the five pipeline steps.

Each step reads the previous step's output and writes its own, as JSON Lines,
one record per paragraph. Keeping the contracts in one file means a step can be
replaced (rule-based, LLM, LoRA, tool-assisted) without touching the others,
and every intermediate result can be inspected and evaluated on its own.

    paragraph ──(1)──> EntityRecord ──(2)──> TripletRecord ──(3)──> SpatialGraph
                                                               │
                                     question ──(4)──> Answer ──(5)──> JustifiedAnswer
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

# The seven relation families of the Wikipedia corpus.
Family = Literal[
    "topological", "cardinal", "metric", "directional_motion",
    "relative", "approximate", "relative_directional",
]

# Where an edge comes from: said in the text, or computed from geometry by a tool,
# or deduced by composition of other edges (step 3).
Layer = Literal["expressed", "computed", "inferred"]

# Agreement between the text and the geometry (step 3).
Plausibility = Literal["consistent", "contradicted", "not_verifiable"]


@dataclass
class Span:
    start: int          # character offsets in the paragraph text
    end: int
    text: str


# ---------------------------------------------------------------- step 1 ---
@dataclass
class Entity:
    id: str                          # local id within the paragraph, e.g. "e1"
    mention: Span
    entity_type: str                 # e.g. city, river, region, building
    wikidata_qid: str | None = None  # linking (gazetteer)
    osm_id: str | None = None        # e.g. "relation/123456"
    link_confidence: float | None = None
    candidates: list[str] = field(default_factory=list)  # before disambiguation


@dataclass
class SpatialIndicator:
    id: str                          # e.g. "s1"
    span: Span                       # trigger words: "north of", "inside", "crosses"
    family: Family | None = None


@dataclass
class EntityRecord:
    paragraph_id: str
    text: str
    entities: list[Entity]
    indicators: list[SpatialIndicator]


# ---------------------------------------------------------------- step 2 ---
@dataclass
class Triplet:
    subject: str                     # Entity.id
    predicate: str                   # canonical label, e.g. "north_of", "within"
    object: str                      # Entity.id
    family: Family
    evidence: Span | None = None     # text that supports it
    confidence: float | None = None
    produced_by: str = ""            # e.g. "lora:cardinal", "llm:zero_shot", "tool:bearing"


@dataclass
class TripletRecord:
    paragraph_id: str
    entities: list[Entity]
    triplets: list[Triplet]


# ---------------------------------------------------------------- step 3 ---
@dataclass
class Edge:
    source: str                      # node id (Wikidata QID when linked)
    predicate: str
    target: str
    family: Family
    layer: Layer
    plausibility: Plausibility | None = None
    provenance: list[str] = field(default_factory=list)  # paragraph ids, tool calls, rule ids


@dataclass
class SpatialGraph:
    graph_id: str
    nodes: dict[str, dict]           # node id -> attributes (name, type, QID, OSM id)
    edges: list[Edge]


# ------------------------------------------------------------- steps 4–5 ---
@dataclass
class ToolCall:
    tool: str                        # MCP tool name, e.g. "compute_relation"
    arguments: dict
    result: dict | str | None = None


@dataclass
class Answer:
    question_id: str
    question: str
    answer: str
    config: str                      # "B1_text", "B2_text_tools", "B3_graph", "P_graph_mcp"
    reasoning_path: list[Edge] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass
class JustifiedAnswer(Answer):
    justification: str = ""          # natural-language explanation
    faithful: bool | None = None     # set by the counterfactual test (step 5)
    abstained: bool = False          # "cannot be determined" is a valid answer


def to_dict(obj) -> dict:
    return asdict(obj)
