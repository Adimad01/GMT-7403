"""Assemble (A, relation, B) triples from triggers and spatial mentions.

Deterministic, rule-based argument attachment, documented in
config/category_criteria.md (section "Argument attachment"):
  * the object (reference) B is the first eligible mention right after the
    trigger, separated by at most an article + two lowercase words + "of"
    ("north of the historic town of X"); otherwise a capitalised name at
    that position becomes an *unlinked* mention;
  * the subject A is the first eligible mention of the clause before the
    trigger, or the mention just before a relative pronoun
    ("X, which lies north of Y"); otherwise a coreference/self-name after
    the trigger ("Located north of Y, the town ..."); otherwise none
    (implicit subject -> rejected later by validation).
"""
from __future__ import annotations

import re

from .common import norm_ws

STOP = ("is|are|was|were|be|been|being|which|that|where|and|or|but|to|from|in|on|at|by|with|for|into|"
        "through|its|their|his|her|it|as|while|when|than|then|also|has|have|had|not|between|near|"
        "north|south|east|west|northern|southern|eastern|western|who|whose|after|before|during|until")
DEMONYM = r"[A-Z][a-z]+(?:ian|ean|ese|ish|ic|an|i)"
GAP_OK = re.compile(r"\s*(?:(?:the|a|an)\s+)?(?:" + DEMONYM + r"\s+)?(?:(?!(?:" + STOP + r")\b)[a-z][a-z'-]*\s+){0,2}(?:of\s+(?:the\s+)?)?")
CLAUSE_BREAK = re.compile(r";|,\s*(?:although|though|but|while|whereas)\b|\s(?:although|whereas)\s|,\s*and\s+(?=(?:the|it|its|this|these|they)\b)|(?<!known\s)(?<!such\s)(?<!well\s)(?<!to\s)(?<!same\s)(?<!served\s)(?<!designated\s)\b(?:as|when|where|after|before|until|once|because|since)\s+(?=(?:it|they|the|this|its|these)\b)")
HEAD_NOUN_AFTER = re.compile(r"\s*-?\s*(?:coast|coastline|border|borders|boundary|frontier|area|areas|region|valley|basin|watershed|"
                             r"catchment|mouth|shore|shores|bank|banks|side|line|railway|station|airport|harbour|harbor|"
                             r"metropolitan|suburbs|plain|plateau|estuary|delta|section|branch|portion|exit|interchange|"
                             r"junction|terminus|crossing|campus|downtown|city\s+centre|town\s+centre|centre|center|"
                             r"headwaters|confluence|corridor|road|highway|route|trail|county\s+line|state\s+line)\b")
LIST_CONT = re.compile(r"\s*(?:\([^()]*\))?\s*(?:,\s*(?:and\s+|or\s+)?|,?\s+(?:and|or)\s+)(?:the\s+)?")
ADJ_MEASURE_PIDS = {"met_length_long", "met_width", "met_height_adj", "met_deep"}
PARTICIPLE_MEASURE = {"covering", "spanning", "occupying", "stretching", "extending", "running", "flowing", "encompassing"}
OBLIQUE_BEFORE = re.compile(r"\b(?:of|in|at|on|to|from|by|with|through|into|near|along|across|towards|toward|between|under|over|for|via|around|past|beyond|after|before|within|inside|outside|than|like|including|and|or)\s+(?:the\s+|a\s+|an\s+)?(?:[\w'’-]+\s+){0,3}$", re.I)
APPOSITIVE_OF = re.compile(r"^\s*(?:[Tt]he\s+)?(?:[a-z]+\s+){1,2}of\s+$")
VERBISH = set("""is are was were be been being lies lie lay lying flows flow runs run rises rise passes pass sits sit stands stand
extends extend stretches stretch crosses cross enters enter joins join ends end begins begin starts start continues continue
turns turn heads head winds wind meanders meander drains drain empties empty located situated set built found placed
positioned nestled perched sited lies remains remain stays stay goes go leads lead reaches reach forms form serves serve
borders border has have had lie also only just mainly mostly partly partially entirely largely primarily directly
immediately due further farther slightly approximately about roughly some nearly almost then still now""".split())
INVERTED = re.compile(r"[\s,]*(?:is|are|lies|lie|stands|stand|sits|sit|was|were|rises|rise|lay|stood)\s+(?:a\s+|an\s+|the\s+)?(?:[a-z][a-z-]*\s+){0,3}")
PREP_START = {"between", "near", "nearby", "nearer", "close", "closer", "very", "not", "a", "within", "in", "on", "at", "to",
              "north", "south", "east", "west", "northeast", "northwest", "southeast", "southwest", "north-east",
              "north-west", "south-east", "south-west", "northern", "southern", "eastern", "western", "due", "just",
              "immediately", "directly", "along", "through", "via", "across", "towards", "toward", "opposite",
              "behind", "above", "below", "beneath", "underneath", "atop", "high", "next", "beside", "alongside",
              "adjacent", "adjoining", "inside", "outside", "around", "far", "from", "by", "flanked", "surrounded"}
TIGHT_GAP = re.compile(r"\s*(?:the\s+)?")
LIST_SEP = re.compile(r"\s*(?:\([^()]{0,60}\))?\s*(?:,\s*(?:and\s+|or\s+)?|\s+(?:and|or|as\s+well\s+as)\s+)(?:the\s+)?")
AND_SEP = re.compile(r"\s*(?:\([^()]{0,60}\))?\s*,?\s*and\s+(?:the\s+)?")
TO_SEP = re.compile(r"\s*(?:\([^()]{0,60}\))?\s*,?\s*(?:[a-z]+\s+)?to\s+(?:the\s+)?")
PRECEDE_GAP = re.compile(r"\s*,?\s*")
FOLLOW_VERB = re.compile(r"\s*,?\s*(?:is|are|lies|lie|lay|stands|stand|rises|rise|sits|sit|was|were|runs|run|flows|flow)\s+(?:the\s+)?")
REL_MARK = re.compile(r",\s*(?:which|that|where|whose)\b|\s(?:which|who)\s")
PROPER = re.compile(r"(?:the\s+)?((?:Mount\s+|Mt\.?\s+|St\.?\s+|Lake\s+|River\s+)?[A-Z][\w'’\-]*(?:\s+(?:(?:of|de|du|la|le|les|des|del|della|di|da|do|dos|das|am|an|der|den|sur|en|y|upon|on|the)\s+)*[A-Z][\w'’\-]*){0,4})")
BADCAP = set("""January February March April May June July August September October November December
Monday Tuesday Wednesday Thursday Friday Saturday Sunday The A An In It Its This That These Those He She
They We I However Although During After Before Since While When Where Which There Here Then Also Today
World War II III Western Eastern Northern Southern Central Upper Lower Greater Old New Christmas Easter Roman Romans Catholic Christian English French German Spanish Italian
Russian American British European Chinese Japanese Indian Muslim Islamic Jewish Protestant""".split())

INSIDE_PATTERNS = {"car_in_the_dir_of", "car_part_of", "car_in_dirern", "car_in_the_dir_rev"}
OBJECT_ROLE_PREDICATES = {"contains", "crosses", "intersects", "overlaps", "touches", "equals"}

SUBJ_KINDS = {"link", "red_link", "link_no_qid", "self_name", "coreference", "pronoun"}
OBJ_KINDS = {"link", "red_link", "link_no_qid", "self_name", "coreference", "unlinked"}


def _eligible(m: dict, kinds: set) -> bool:
    if m["kind"] not in kinds:
        return False
    if m["kind"] == "link":
        return m.get("is_spatial") is True
    return True


def parse_quantity(groups: dict, text: str) -> dict:
    num = groups.get("num")
    val = None
    if num:
        try:
            val = float(num.replace(",", ".")) if re.fullmatch(r"\d+,\d{1,2}", num) else float(num.replace(",", ""))
        except ValueError:
            val = None
    return {"value": val, "unit": re.sub(r"\s+", " ", groups.get("unit", "")) or None, "text": text}


class Assembler:
    def __init__(self, par: dict, mentions: list[dict], sentences: list[tuple[int, int]]):
        self.par = par
        self.text = par["text"]
        self.nt = norm_ws(self.text)
        self.mentions = mentions
        self.sentences = sentences
        self.new_mentions: list[dict] = []

    # ----------------------------------------------------------------- utils
    def sentence_of(self, pos: int) -> tuple[int, int]:
        for s, e in self.sentences:
            if s <= pos < e:
                return s, e
        return 0, len(self.text)

    def all_mentions(self):
        return sorted(self.mentions + self.new_mentions, key=lambda m: m["start"])

    def _overlaps_any(self, s, e):
        return any(s < m["end"] and m["start"] < e for m in self.all_mentions())

    def _unlinked_at(self, pos: int, sent_end: int):
        m = PROPER.match(self.nt, pos)
        if not m:
            return None
        s, e = m.start(1), m.end(1)
        words = self.nt[s:e].split()
        while words and words[-1].lower() in {"of", "de", "du", "la", "le", "the", "and", "on"}:
            words.pop()
        if not words or words[0] in BADCAP or all(w in BADCAP for w in words):
            return None
        if len(words) == 1 and re.fullmatch(DEMONYM, words[0]) and re.match(r"\s+[a-z]", self.nt[s + len(words[0]):]):
            return None
        e = s + len(" ".join(words)) if self.nt[s:e].startswith(" ".join(words)) else e
        surf = self.text[s:e]
        if e > sent_end or self._overlaps_any(s, e) or len(surf) < 3:
            return None
        nm = {"start": s, "end": e, "surface": surf, "kind": "unlinked", "link_title": None,
              "mention_id": f"{self.par['paragraph_id']}_u{len(self.new_mentions):02d}", "is_spatial": None}
        self.new_mentions.append(nm)
        return nm

    def obj_after(self, pos: int, sent_end: int, gap_rx=GAP_OK):
        cands = [m for m in self.all_mentions() if pos <= m["start"] < sent_end]
        if cands:
            m0 = cands[0]
            if gap_rx.fullmatch(self.nt[pos:m0["start"]]):
                if HEAD_NOUN_AFTER.match(self.nt, m0["end"]):
                    return None   # the mention only modifies a common noun: the real object is not an entity mention
                return m0 if _eligible(m0, OBJ_KINDS) else None
        # unlinked name directly after the trigger (only "the" allowed in between)
        tg = TIGHT_GAP.match(self.nt, pos)
        return self._unlinked_at(tg.end(), sent_end) if tg else None

    def obj_list(self, pos: int, sent_end: int):
        first = self.obj_after(pos, sent_end)
        if not first:
            return []
        out = [first]
        while len(out) < 10:
            sep = LIST_SEP.match(self.nt, out[-1]["end"])
            if not sep:
                break
            nxt = self.obj_after(sep.end(), sent_end, gap_rx=TIGHT_GAP)
            if not nxt or nxt in out:
                break
            out.append(nxt)
        return out

    def subject(self, trig_start: int, sent: tuple[int, int], exclude: set, trig=None, obj_end=None):
        s0 = sent[0]
        for mm in CLAUSE_BREAK.finditer(self.nt, sent[0], trig_start):
            s0 = mm.end()
        allm = self.all_mentions()
        # (B) trigger inside a parenthesis: subject is the mention just before "("
        op = self.nt.rfind("(", s0, trig_start)
        if op >= 0 and self.nt.find(")", op, trig_start) < 0 and trig is not None and trig.category == "directional_motion":
            return None, "motion_in_parenthesis"
        if op >= 0 and self.nt.find(")", op, trig_start) < 0:
            before = [m for m in allm if m["end"] <= op and m["start"] >= sent[0] and m["mention_id"] not in exclude
                      and _eligible(m, SUBJ_KINDS)]
            inside = [m for m in allm if m["start"] > op and m["end"] <= trig_start and m["mention_id"] not in exclude
                      and _eligible(m, SUBJ_KINDS)]
            if inside:
                return inside[0], "parenthesis_first"
            if before and re.fullmatch(r"[\s,]*", self.nt[before[-1]["end"]:op]):
                return before[-1], "before_parenthesis"
            return None, "parenthesis_without_head_mention"
        cands = [m for m in allm if m["start"] >= s0 and m["end"] <= trig_start
                 and m["mention_id"] not in exclude and _eligible(m, SUBJ_KINDS)]
        # (C) prepositional trigger directly after a noun phrase that is a mention:
        # "the Actual Ground Position Line between India and Pakistan" (checked before oblique filtering)
        if trig is not None and cands:
            first_word = trig.text.split()[0].lower() if trig.text.split() else ""
            last = cands[-1]
            chained = re.search(r",\s*$", self.nt[max(s0, last["start"] - 3):last["start"]]) and \
                any(m["end"] <= last["start"] and re.fullmatch(r",\s*", self.nt[m["end"]:last["start"]]) for m in allm)
            # not when the mention is itself a container/endpoint ("a mountain in eastern Serbia on the
            # outskirts of Pirot", "to and from Manhattan via ...", "bank of the river Moselle between ...")
            container = re.search(r"\b(?:in|within|from|to|and|or|into|across|bank\s+of\s+the(?:\s+river)?|banks\s+of\s+the)\s+(?:the\s+)?(?:[a-z][\w-]*\s+){0,2}$",
                                  self.nt[max(s0, last["start"] - 40):last["start"]])
            if first_word in PREP_START and re.fullmatch(r"\s+", self.nt[last["end"]:trig_start]) and trig.category != "metric" \
                    and not chained and not container and not getattr(trig, "composite_of", None):
                return last, "adjacent_np"
        # (E) trigger attached to a noun that is not a mention ("the shelf break south of Iceland",
        # "the village of Taipak on the right bank", "a 6 km lake covering 240 acres"):
        # the located thing is not an entity mention -> no subject, unless the noun is the
        # predicate of a copula ("X is a village near Y", "X is a 16 mile long river")
        if trig is not None and not getattr(trig, "composite_of", None):
            words = trig.text.split()
            fw = words[0].lower() if words else ""
            applies = (trig.category != "metric" and fw in PREP_START) or \
                      (trig.category == "metric" and fw in PARTICIPLE_MEASURE)
            if applies:
                pre = self.nt[s0:trig_start]
                toks = re.findall(r"[\w'’()-]+|[,;:]", pre)
                while toks and toks[-1].lower() in VERBISH and toks[-1].lower().endswith("ly"):
                    toks.pop()
                if toks:
                    w = toks[-1]
                    last_m = cands[-1] if cands else None
                    in_mention = bool(last_m and re.fullmatch(r"\s*", self.nt[last_m["end"]:trig_start]))
                    is_noun = bool(re.fullmatch(r"[a-z][a-z'-]+", w)) and w not in VERBISH and not w.endswith(("ed", "ing", "ly"))
                    is_name = bool(re.fullmatch(r"[A-Z][\w'’-]+", w)) and w not in BADCAP and len(toks) > 1
                    if (is_noun or is_name) and not in_mention:
                        cop = re.search(r"\b(?:is|are|was|were|becomes|became|remains|being|,)\s+(?:a|an|the|one\s+of\s+the)\s+(?:[\w()'’.,-]+\s+){0,6}" + re.escape(w) + r"\s*$", pre)
                        if not cop:
                            return None, "attached_to_non_mention_noun"
        # obliques ("through the centre of Velsk", "In 1950, in X") and list continuations
        # ("Rajasthan in the west, Punjab, ...") are not subjects
        def oblique(m):
            before = self.nt[s0:m["start"]]
            if APPOSITIVE_OF.fullmatch(before):
                return False
            if OBLIQUE_BEFORE.search(before):
                return True
            prev = [x for x in allm if x["end"] <= m["start"] and x["start"] >= s0]
            if prev and LIST_CONT.fullmatch(self.nt[prev[-1]["end"]:m["start"]]):
                return True
            return False
        cands = [m for m in cands if not oblique(m)]
        if cands:
            marks = [mm.start() for mm in REL_MARK.finditer(self.nt, cands[0]["end"], trig_start)]
            if marks:
                prior = [c for c in cands if c["end"] <= marks[-1]]
                if prior:
                    return prior[-1], "relative_clause"
            return cands[0], "clause_first"
        # (D) inverted sentence: "Opposite X on the shore of Y is Z"
        if obj_end is not None:
            mm = INVERTED.match(self.nt, obj_end)
            pos = obj_end
            # skip trailing PPs up to the copula
            cop = re.compile(r"[^.;]*?\s(?:is|are|lies|lie|stands|stand|sits|sit|was|were|lay|stood)\s+(?:a\s+|an\s+|the\s+)?(?:[a-z][a-z-]*\s+){0,3}")
            m2 = cop.match(self.nt, pos)
            if m2 and m2.end() <= sent[1] and not re.search(r"[,;]\s*(?:and|but|which|where)\b", self.nt[pos:m2.end()]):
                nxt = [m for m in allm if m["start"] == m2.end() and m["mention_id"] not in exclude and _eligible(m, SUBJ_KINDS | {"unlinked"})]
                if not nxt:
                    um = self._unlinked_at(m2.end(), sent[1])
                    nxt = [um] if um else []
                if nxt and s0 == sent[0] and re.fullmatch(r"\s*(?:And\s+|But\s+)?", self.nt[sent[0]:trig_start]) and not any(m["end"] <= trig_start and m["start"] >= sent[0] and _eligible(m, SUBJ_KINDS) for m in allm):
                    return nxt[0], "inverted"
        # participial fronting: "Located north of Y, the town ..." (subject right after the first comma)
        after = [m for m in allm if m["start"] >= (obj_end or trig_start) and m["end"] <= sent[1]
                 and m["mention_id"] not in exclude and m["kind"] in ("self_name", "coreference")]
        if after and obj_end is not None and re.fullmatch(r"[^,;.]*,\s*", self.nt[obj_end:after[0]["start"]]):
            return after[0], "postposed"
        return None, "implicit"

    # ----------------------------------------------------------------- build
    def build(self, triggers: list) -> list[dict]:
        rels = []
        for t in triggers:
            sent = self.sentence_of(t.start)
            out = self._build_one(t, sent)
            for r in out:
                r.update({"category": t.category, "predicate": t.predicate, "pattern_id": t.pattern_id,
                          "trigger": {"start": t.start, "end": t.end, "text": t.text},
                          "sentence": {"start": sent[0], "end": sent[1]}, "composite_of": t.composite_of,
                          "qualifier": t.groups.get("dir") if t.category == "metric" else
                          ("inside_reference" if t.pattern_id in INSIDE_PATTERNS else None)})
                pos = [t.start, t.end]
                for k in ("subject", "object", "object2"):
                    if r.get(k):
                        pos += [r[k]["start"], r[k]["end"]]
                s, e = min(pos), max(pos)
                r["evidence"] = {"start": s, "end": e, "text": self.text[s:e]}
                rels.append(r)
        return rels

    def _build_one(self, t, sent) -> list[dict]:
        a = t.args
        if a in ("obj_after", "obj_after_list", "obj_after_reverse", "obj_list_reverse"):
            objs = self.obj_list(t.end, sent[1]) if a.endswith("list") or a == "obj_list_reverse" else \
                [o for o in [self.obj_after(t.end, sent[1])] if o]
            if not objs:
                return [self._empty(t, sent, "no_object")]
            subj, how = self.subject(t.start, sent, {o["mention_id"] for o in objs}, trig=t, obj_end=objs[-1]["end"])
            res = []
            for o in objs:
                if a in ("obj_after_reverse", "obj_list_reverse"):
                    res.append({"subject": o, "object": subj, "subject_source": "reversed:" + how, "reversed": True})
                else:
                    res.append({"subject": subj, "object": o, "subject_source": how})
            return res
        if a == "dir_reverse":
            prev = [m for m in self.all_mentions() if m["end"] <= t.start and m["start"] >= sent[0]
                    and PRECEDE_GAP.fullmatch(self.nt[m["end"]:t.start]) and _eligible(m, OBJ_KINDS)]
            b = prev[-1] if prev else None
            if b is None:
                fv = FOLLOW_VERB.match(self.nt, t.end)
                if fv:
                    b = self.obj_after(fv.end(), sent[1], gap_rx=TIGHT_GAP)
            if b is None:
                return [self._empty(t, sent, "no_object")]
            subj, how = self.subject(t.start if b["start"] > t.start else b["start"], sent, {b["mention_id"]}, trig=None)
            return [{"subject": b, "object": subj, "subject_source": "reversed:" + how, "reversed": True}]
        if a in ("pair_and", "pair_from_to"):
            o1 = self.obj_after(t.end, sent[1])
            if not o1:
                return [self._empty(t, sent, "no_object")]
            sep = (AND_SEP if a == "pair_and" else TO_SEP).match(self.nt, o1["end"])
            o2 = self.obj_after(sep.end(), sent[1], gap_rx=TIGHT_GAP) if sep else None
            if not o2:
                return [self._empty(t, sent, "no_second_object")]
            subj, how = self.subject(t.start, sent, {o1["mention_id"], o2["mention_id"]}, trig=t, obj_end=o2["end"])
            return [{"subject": subj, "object": o1, "object2": o2, "subject_source": how}]
        if a in ("quantity", "quantity_obj"):
            q = parse_quantity(t.groups, t.text)
            o = None
            if a == "quantity_obj":
                o = self.obj_after(t.end, sent[1])
                if not o:
                    return [self._empty(t, sent, "no_object")]
            if a == "quantity" and t.pattern_id in ("met_length_hyphen", "met_area_hyphen") and \
                    re.search(r"\b(?:the|its|their|this)\s+$", self.nt[max(0, t.start - 8):t.start]):
                nxt = [m for m in self.all_mentions() if t.end <= m["start"] < sent[1]]
                if nxt and re.fullmatch(r"(?:\s*\([^()]*\))?\s*(?:[a-z-]+\s+){0,2}", self.nt[t.end:nxt[0]["start"]]) and _eligible(nxt[0], SUBJ_KINDS):
                    return [{"subject": nxt[0], "object": None, "quantity": q, "subject_source": "modified_noun"}]
                return [self._empty(t, sent, "modified_noun_not_found")]
            if a == "quantity" and t.pattern_id in ADJ_MEASURE_PIDS and re.match(r"\s+(?!and\b|or\b|in\b|at\b|from\b|to\b|with\b|by\b|of\b)[a-z][a-z-]+", self.nt[t.end:t.end + 30]) \
                    and re.search(r"\b(?:a|an|the|its|their)\s+(?:[\w.,()-]+\s+){0,3}$", self.nt[max(0, t.start - 40):t.start]):
                pre = self.nt[sent[0]:t.start]
                if not re.search(r"\b(?:is|are|was|were|being|becomes|became|remains)\s+(?:a|an)\s+(?:[\w.,()-]+\s+){0,4}$", pre):
                    return [self._empty(t, sent, "measure_modifies_other_noun")]
            subj, how = self.subject(t.start, sent, {o["mention_id"]} if o else set(), trig=t, obj_end=o["end"] if o else None)
            return [{"subject": subj, "object": o, "quantity": q, "subject_source": how}]
        return [self._empty(t, sent, "unknown_args")]

    def _empty(self, t, sent, why):
        return {"subject": None, "object": None, "subject_source": None, "failure": why}


def role_of_object(predicate: str) -> str:
    return "object" if predicate in OBJECT_ROLE_PREDICATES else "reference"
