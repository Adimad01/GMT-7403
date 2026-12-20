"""Strategy interface and registry.

A strategy owns *how the model is prompted*, nothing else. It never chooses
which examples to use and never touches the dataset -- that is fixed by the
manifests, so the only thing that varies between arms is the prompting.

Add a strategy by subclassing `Strategy`, giving it a `name`, and decorating it
with `@register`. It becomes runnable immediately; no other file changes.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..config import PROMPT_VERSION
from ..data import Demo, Example
from ..parsing import parse_label

_REGISTRY: dict[str, type["Strategy"]] = {}


def register(cls):
    _REGISTRY[cls.name] = cls
    return cls


def get_strategy(name: str) -> type["Strategy"]:
    if name not in _REGISTRY:
        raise KeyError(f"unknown strategy '{name}'. available: {available()}")
    return _REGISTRY[name]


def available() -> list[str]:
    return sorted(_REGISTRY)


@dataclass
class StrategyResult:
    prediction: str | None          # parsed label, or None if unparseable
    parse_rule: str                 # which parsing rule fired
    raw: str                        # final raw completion
    trace: list[dict] = field(default_factory=list)   # every call made
    n_calls: int = 0


@dataclass
class Context:
    relation: str
    labels: list[str]
    seed: int
    generate: callable              # (prompt, seed) -> str
    demos: dict[str, list[Demo]] | None = None
    kg: dict[str, dict] | None = None   # stored facts, or None for no store


class Strategy(ABC):
    name: str = ""
    description: str = ""

    # ---- shared prompt scaffolding -------------------------------------
    @staticmethod
    def task_header(relation: str, labels: list[str]) -> str:
        noun = {"topological": "topological relation",
                "cardinal": "cardinal direction",
                "relative": "relative direction"}[relation]
        if PROMPT_VERSION == "v2" and relation == "topological":
            return Strategy.detailed_header(labels)
        if PROMPT_VERSION == "v2" and relation == "cardinal":
            return Strategy.cardinal_header(labels)
        return (f"You are given a description of the spatial arrangement of two "
                f"places. Identify the {noun} that holds between them.\n\n"
                f"Allowed answers: {', '.join(labels)}\n")

    # Geometric definitions only. They deliberately avoid the indicator words held
    # out for the trigger-disjoint test set (encompass, enclose, span, coextensive,
    # extend, into, overlap, bound, within, inside, sits), so the definitions cannot
    # hand the model the test trigger phrases; the label names themselves remain.
    TOPOLOGICAL_DEFINITIONS = {
        "within": "the subject lies entirely in the interior of the object; the object "
                  "is the larger, surrounding place (a town in a district).",
        "contains": "the object lies entirely in the interior of the subject; the subject "
                    "is the larger, surrounding place (a district and one of its towns). "
                    "The reverse of within.",
        "part_of": "the subject is a component or subdivision of the object, a piece of a "
                   "larger whole rather than merely located in it.",
        "touches": "the two places share a common border or edge but no area; they are "
                   "neighbours or adjacent.",
        "crosses": "a linear feature (river, road, railway, pipeline, border line) runs "
                   "through or across the other place, entering on one side and leaving "
                   "on another.",
        "intersects": "two linear features meet or cross each other at a point, such as a "
                      "road junction or a river meeting a road.",
        "overlaps": "the two areas share part of their area, but each also has area outside "
                    "the other; neither is fully in the interior of the other.",
        "disjoint": "the two places have no point in common; they are separate.",
        "equals": "the two places occupy the same area: the same boundary under two names.",
    }

    @staticmethod
    def detailed_header(labels: list[str]) -> str:
        defs = "\n".join(f"- {l}: {Strategy.TOPOLOGICAL_DEFINITIONS[l]}" for l in labels)
        return ("You are an expert in geographic information science. You are given a "
                "sentence from Wikipedia that describes how two places are arranged in "
                "space, and you must identify the topological relation between them.\n\n"
                "The relation is read from the SUBJECT to the OBJECT: 'A within B' means A "
                "lies in the interior of B, which is not the same as 'B within A'. Base your "
                "answer on what the sentence says about these two places, using what you "
                "know about the kind of place each one is (city, region, river, road, ...) "
                "to settle doubts. When several labels seem possible, choose the most "
                "specific one the sentence supports.\n\n"
                f"Allowed answers, with their meaning:\n{defs}\n\n"
                f"Allowed answers: {', '.join(labels)}\n")

    # Cardinal definitions. On the cardinal trigger-disjoint split the held-out frames
    # are the "in ..." constructions (in the north, in northern X, in the north of X)
    # and "at the X of"; the definitions and the header avoid those phrasings, so they
    # cannot hand the model the test wording. The direction words themselves cannot be
    # avoided: they are the labels.
    _CARD_DEF = ("the subject lies toward the {d} of the object: either outside it, beyond "
                 "its {adj} side, or inside it, occupying its {adj} portion.{extra}")
    CARDINAL_DEFINITIONS = {
        "north_of": _CARD_DEF.format(d="north", adj="northern", extra=" The reverse of south_of."),
        "south_of": _CARD_DEF.format(d="south", adj="southern", extra=" The reverse of north_of."),
        "east_of": _CARD_DEF.format(d="east", adj="eastern", extra=" The reverse of west_of."),
        "west_of": _CARD_DEF.format(d="west", adj="western", extra=" The reverse of east_of."),
        "northeast_of": _CARD_DEF.format(d="north-east", adj="north-eastern",
                                         extra=" A diagonal between north and east; the reverse of southwest_of."),
        "northwest_of": _CARD_DEF.format(d="north-west", adj="north-western",
                                         extra=" A diagonal between north and west; the reverse of southeast_of."),
        "southeast_of": _CARD_DEF.format(d="south-east", adj="south-eastern",
                                         extra=" A diagonal between south and east; the reverse of northwest_of."),
        "southwest_of": _CARD_DEF.format(d="south-west", adj="south-western",
                                         extra=" A diagonal between south and west; the reverse of northeast_of."),
    }

    @staticmethod
    def cardinal_header(labels: list[str]) -> str:
        defs = "\n".join(f"- {l}: {Strategy.CARDINAL_DEFINITIONS[l]}" for l in labels)
        return ("You are an expert in geographic information science. You are given a "
                "sentence from Wikipedia that describes how two places are arranged in "
                "space, and you must identify the cardinal direction of one place with "
                "respect to the other.\n\n"
                "The direction is read from the SUBJECT to the OBJECT: 'A north_of B' means "
                "A is the northern one and B is the reference, which is the same as 'B "
                "south_of A' and the opposite of 'A south_of B'. The sentence does not always "
                "name the subject first. It may describe the object and then say which place "
                "lies on one of its sides: 'B is bordered to the north by A', 'B has A to its "
                "north' and a list of neighbours such as 'B borders C to the west and A to the "
                "north' all mean A north_of B. The subject may also lie inside the object, in "
                "one part of it: 'A occupies the northern part of B' means A north_of B.\n\n"
                "Base your answer on what the sentence says about these two places, using "
                "what you know about where they are to settle doubts. Choose a diagonal label "
                "(northeast_of, northwest_of, southeast_of, southwest_of) only when the "
                "direction between the two places is diagonal; when the sentence gives a finer "
                "bearing (north-northeast), choose the nearest of the eight directions.\n\n"
                f"Allowed answers, with their meaning:\n{defs}\n\n"
                f"Allowed answers: {', '.join(labels)}\n")

    @staticmethod
    def facts(ex: Example, ctx: "Context") -> str:
        """Stored facts about the places this question names, or nothing.

        Only those places. The store holds every evaluation entity, and
        pasting all of them would bury the three that matter in several
        hundred that do not, besides costing the context window.

        The relation under test is never among these facts: the store is
        built without it, and checked by scripts/check_kg.py.
        """
        if not ctx.kg:
            return ""
        if ctx.kg.get("__full__"):
            return Strategy.full_facts(ex, ctx)
        names = [n for n in (ex.observer, ex.subject, ex.target) if n]
        lines = []
        for name in dict.fromkeys(names):          # keep order, drop repeats
            f = ctx.kg.get(name)
            if not f:
                continue
            bits = [f.get("kind", "place")]
            if f.get("lat") is not None:     # entities without a verified geometry carry their type only
                bits.append(f"centre {f['lat']:.2f}, {f['lon']:.2f}")
            if f.get("extent_km"):
                bits.append(f"extent {f['extent_km'][0]}x{f['extent_km'][1]} km")
            if f.get("bbox"):
                b = f["bbox"]
                bits.append(f"bounds S{b[0]:.2f} W{b[1]:.2f} N{b[2]:.2f} E{b[3]:.2f}")
            if f.get("context"):
                bits.append("in " + ", ".join(f["context"]))
            lines.append(f"- {name}: " + "; ".join(bits))
        if not lines:
            return ""
        return "Known facts about these places:\n" + "\n".join(lines) + "\n\n"

    @staticmethod
    def full_facts(ex: Example, ctx: "Context") -> str:
        """OSM geometry summary + OSM tags + Wikidata statements (kg_mode "full").

        The store (kg_<set>_full.json) already leaves out every Wikidata
        statement that can state a relation between two places: located in
        (P131), part of (P361), shares border with (P47), next to water (P206),
        description and aliases. On top of that, any fact that names the OTHER
        place of this question is dropped here, so "country: Romania" is never
        shown when the object is Romania.
        """
        names = [n for n in (ex.observer, ex.subject, ex.target) if n]
        lines = []
        for name in dict.fromkeys(names):
            f = ctx.kg.get(name)
            if not f:
                continue
            others = [o.lower() for o in names if o != name and len(o) > 2]
            ok = lambda v: not any(o in str(v).lower() for o in others)
            geo = [f.get("kind", "place")]
            if f.get("lat") is not None:
                geo.append(f"centre {f['lat']:.2f}, {f['lon']:.2f}")
            if f.get("extent_km"):
                geo.append(f"extent {f['extent_km'][0]}x{f['extent_km'][1]} km")
            if f.get("bbox"):
                b = f["bbox"]
                geo.append(f"bounds S{b[0]:.2f} W{b[1]:.2f} N{b[2]:.2f} E{b[3]:.2f}")
            if f.get("geometry_kind"):
                geo.append(f"OSM shape {f['geometry_kind']}")
            out = [f"- {name}: " + "; ".join(geo)]
            tags = [f"{k}={v}" for k, v in (f.get("osm_tags") or {}).items() if ok(v)]
            if tags:
                out.append("  OpenStreetMap tags: " + ", ".join(tags))
            wd = [f"{k}: {v}" for k, v in (f.get("wikidata") or {}).items() if ok(v)]
            if wd:
                out.append("  Wikidata: " + "; ".join(wd))
            lines.append("\n".join(out))
        if not lines:
            return ""
        return ("Known facts about these places (OpenStreetMap and Wikidata):\n"
                + "\n".join(lines) + "\n\n")

    @staticmethod
    def question(ex: Example, ctx: "Context | None" = None) -> str:
        head = Strategy.facts(ex, ctx) if ctx is not None else ""
        return (head
                + f"Description: {ex.text}\n"
                f"Subject: {ex.subject}\n"
                f"Object: {ex.target}\n"
                f"Question: what is the relation of the subject with respect to "
                f"the object?\n")

    @staticmethod
    def demo_block(ex: Example, ctx: "Context") -> str:
        """The pinned worked examples for this row, or nothing.

        Same text as the few_shot prompt. Empty whenever the strategy loaded no
        demonstrations, so the zero-shot strategies are unchanged byte for byte.
        """
        if not ctx.demos:
            return ""
        demos = ctx.demos.get(ex.key)
        if not demos:
            raise RuntimeError(
                f"no pinned demonstrations for row {ex.row_index}. The few-shot "
                "manifest is out of sync with the eval manifest.")
        blocks = [f"Description: {d.text}\n"
                  f"Subject: {d.subject}\n"
                  f"Object: {d.target}\n"
                  f"ANSWER: {d.label}\n" for d in demos]
        return "\nWorked examples:\n\n" + "\n".join(blocks) + "\nNow the new case.\n"

    def head(self, ex: Example, ctx: "Context") -> str:
        """Task header, then the worked examples when this strategy has any."""
        return self.task_header(ctx.relation, ctx.labels) + self.demo_block(ex, ctx)

    @staticmethod
    def answer_instruction() -> str:
        return ("End your reply with a single line in exactly this form:\n"
                "ANSWER: <label>\n")

    # ---- interface ------------------------------------------------------
    @abstractmethod
    def build_prompt(self, ex: Example, ctx: Context) -> str:
        """The first (often only) prompt."""

    def run(self, ex: Example, ctx: Context) -> StrategyResult:
        """Default single-call execution. Multi-step strategies override this."""
        prompt = self.build_prompt(ex, ctx)
        raw = ctx.generate(prompt, ctx.seed)
        label, rule = parse_label(raw, ctx.labels, ctx.relation)
        return StrategyResult(prediction=label, parse_rule=rule, raw=raw,
                              trace=[{"step": "answer", "prompt": prompt, "output": raw}],
                              n_calls=1)
