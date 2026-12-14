"""Wikidata enrichment: compact entity records and coarse spatial typing."""
from __future__ import annotations

import re

from .http import ApiClient

# Coarse spatial types, inferred from the English labels of P31 classes and,
# if needed, of their P279 superclasses (two levels). Order matters: the
# first matching type wins.
TYPE_KEYWORDS = [
    ("non_spatial", r"^(human|person|family name|given name|taxon|film|album|song|book|literary work|"
                    r"television series|video game|sports team|association football club|political party|"
                    r"battle|war|military operation|election|treaty|dynasty|noble family|ethnic group|"
                    r"language|newspaper|magazine|company|business|enterprise|record label|band|musical group|"
                    r"year|calendar year|decade|century|historical period|era|ship|aircraft|award|"
                    r"religion|religious order|organization|organisation|academic discipline)$"),
    ("river", r"\b(river|stream|tributary|creek|brook|watercourse|wadi|distributary|canal|channel|rivulet|bayou|burn)\b"),
    ("lake", r"\b(lake|reservoir|lagoon|pond|loch|tarn|oxbow|crater lake)\b"),
    ("sea_water", r"\b(sea|ocean|bay|gulf|strait|sound|fjord|estuary|inlet|cove|harbour|harbor|bight|marginal sea)\b"),
    ("mountain", r"\b(mountain|peak|summit|hill|volcano|massif|mountain range|ridge|mountain pass|pass|stratovolcano|"
                 r"butte|mesa|fell|knoll|mount|hills|highland|plateau|escarpment|cirque|col)\b"),
    ("island", r"\b(island|islet|archipelago|atoll|skerry|river island|lake island)\b"),
    ("protected_area", r"\b(national park|nature reserve|protected area|wildlife refuge|park|regional park|"
                       r"provincial park|state park|conservation area|wilderness area|biosphere reserve|"
                       r"national forest|ramsar site|natural monument|special area of conservation)\b"),
    ("landform", r"\b(valley|glacier|desert|plain|canyon|gorge|waterfall|beach|forest|cave|peninsula|cape|"
                 r"headland|dune|wetland|marsh|swamp|basin|delta|spring|geyser|cliff|crater|landform|moor|heath|"
                 r"steppe|natural region|geographic region|physiographic|watershed|drainage basin)\b"),
    ("road", r"\b(road|highway|motorway|street|avenue|route|expressway|freeway|trail|turnpike|parkway|boulevard|"
             r"autobahn|autoroute|interstate|state highway|national road|trunk road|bypass|thoroughfare|path|"
             r"railway line|railway|rail line|tunnel)\b"),
    ("landmark", r"\b(building|church|cathedral|basilica|castle|tower|bridge|monument|museum|palace|fort|fortress|"
                 r"fortification|temple|abbey|monastery|priory|chapel|mosque|synagogue|shrine|station|stadium|"
                 r"lighthouse|dam|square|plaza|airport|arena|theatre|theater|hall|manor|house|villa|"
                 r"archaeological site|ruins|cemetery|statue|memorial|mill|lock|harbour|port|campus|"
                 r"structure|architectural|château|chateau|hotel|hospital|mine|quarry|power station|"
                 r"skyscraper|observatory|zoo|garden|amusement park|heritage site|historic site|site)\b"),
    ("settlement", r"\b(city|town|village|hamlet|commune|comune|frazione|municipality|borough|suburb|neighbourhood|"
                   r"neighborhood|human settlement|settlement|locality|census-designated place|"
                   r"unincorporated community|capital|metropolis|urban area|quarter|ward|township|"
                   r"big city|market town|ghost town|village of|town of|city of|urban|"
                   r"populated place|community|cdp|gmina|selo|posyolok|stanitsa|aul|municipio|"
                   r"localit|ortsteil|ortschaft|stadtteil|arrondissement of paris)\b"),
    ("admin_region", r"\b(county|province|state|region|district|department|prefecture|oblast|krai|canton|"
                     r"administrative|country|sovereign state|territory|governorate|voivodeship|raion|rayon|"
                     r"arrondissement|parish|census division|regional county|federal subject|emirate|"
                     r"autonomous|metropolitan|division|commonwealth|kingdom|republic|duchy|county seat|"
                     r"constituency|électorale|historical region|historic county|cultural region|okrug|"
                     r"municipal unit|regional unit|island country|constituent country|local government|"
                     r"unitary authority|historical country|former country|colony)\b"),
]
_TYPE_RX = [(t, re.compile(rx, re.I)) for t, rx in TYPE_KEYWORDS]


def make_client(cfg: dict) -> ApiClient:
    return ApiClient("wikidata", cfg, cfg["wikidata"]["min_interval_s"], cache=False)


def _claim_values(claims: dict, prop: str) -> list:
    out = []
    for c in claims.get(prop, []):
        ms = c.get("mainsnak", {})
        if ms.get("snaktype") != "value":
            continue
        rank = c.get("rank")
        if rank == "deprecated":
            continue
        dv = ms.get("datavalue", {})
        v = dv.get("value")
        t = dv.get("type")
        if t == "wikibase-entityid":
            out.append({"id": v.get("id"), "rank": rank})
        elif t == "globecoordinate":
            if v.get("globe", "").endswith("Q2"):
                out.append({"lat": v["latitude"], "lon": v["longitude"], "rank": rank})
        elif t == "quantity":
            unit = v.get("unit", "")
            out.append({"amount": float(v["amount"]), "unit": unit.rsplit("/", 1)[-1] if unit != "1" else None, "rank": rank})
        elif t == "string":
            out.append({"value": v, "rank": rank})
    return out


def compact(entity: dict, props: dict) -> dict:
    qid = entity["id"]
    claims = entity.get("claims", {})
    rec = {
        "qid": qid,
        "url": f"https://www.wikidata.org/wiki/{qid}",
        "label": entity.get("labels", {}).get("en", {}).get("value"),
        "description": entity.get("descriptions", {}).get("en", {}).get("value"),
        "aliases": [a["value"] for a in entity.get("aliases", {}).get("en", [])],
        "enwiki": entity.get("sitelinks", {}).get("enwiki", {}).get("title"),
        "missing": "missing" in entity,
        "redirect_to": entity.get("redirects", {}).get("to") if entity.get("redirects") else None,
    }
    for pid, name in props.items():
        vals = _claim_values(claims, pid)
        if vals:
            rec[pid] = vals
    return rec


def fetch_entities(client: ApiClient, cfg: dict, qids: list[str], props_mode: str = "full") -> list[dict]:
    """props_mode 'full' -> labels/aliases/descriptions/claims/sitelinks ; 'class' -> labels + claims."""
    out = []
    batch = cfg["wikidata"]["batch"]
    props = cfg["wikidata"]["properties"]
    want = "labels|descriptions|aliases|claims|sitelinks" if props_mode == "full" else "labels|claims"
    for i in range(0, len(qids), batch):
        chunk = qids[i:i + batch]
        params = {"action": "wbgetentities", "ids": "|".join(chunk), "props": want, "languages": "en",
                  "sitefilter": "enwiki", "format": "json", "maxlag": 5}
        res = client.request_json(cfg["wikidata"]["api"], params=params) or {}
        ents = res.get("entities", {})
        for q in chunk:
            e = ents.get(q)
            if not e:
                out.append({"qid": q, "missing": True})
                continue
            if "redirects" in e:
                e["id"] = q
            out.append(compact(e, props))
    return out


NON_SPATIAL_RX = re.compile(
    r"\b(human|language|dialect|writing system|alphabet|script|ethnic group|people|tribe|war|wars|battle|siege|campaign|"
    r"military operation|military unit|dispute|treaty|election|dynasty|family|company|business|enterprise|agency|"
    r"organization|organisation|commission|association|club|team|political party|band|musical group|film|album|song|"
    r"book|literary work|written work|television series|newspaper|magazine|award|religion|denomination|religious order|"
    r"public office|position|sport|discipline|hobby|occupation|profession|chemical|compound|stereoisomers|"
    r"type of wood|material|food|dish|taxon|species|shape|sign|service|list|wikimedia|disambiguation|calendar|year|"
    r"decade|century|historical period|era|event|festival|concept|feature type|designation|ship|aircraft|vehicle|"
    r"academic|field of study|branch of|style|movement|genre|unit of|legal|law|form of government|title|honorific|"
    r"fictional|deity|mythical|software|website|brand|product|ministry|legislature|parliament|assembly|convention|"
    r"agreement|cruiser|warship|battleship|destroyer|submarine|frigate|armed forces|navy|army|air force|act of|"
    r"industry|orthography|overview article|cellular|soil type|electricity|statute|court|council|government)\b", re.I)
BOUNDARY_RX = re.compile(r"\b(border|boundary|frontier|demarcation line|line of control)\b", re.I)


def classify_labels(labels: list[str]) -> str | None:
    for t, rx in _TYPE_RX:
        if t == "non_spatial":
            continue
        for lab in labels:
            if lab and rx.search(lab):
                return t
    for lab in labels:
        if lab and BOUNDARY_RX.search(lab):
            return "boundary"
    return None


def coarse_type(rec: dict, classes: dict) -> tuple[str, list[str]]:
    """Return (coarse_type, class labels used).

    1. geographic type from the direct P31 classes, then from their P279 superclasses;
    2. otherwise non_spatial if a class label names a non-place (person, language,
       event, organisation, work, list...);
    3. items with no P31 but a P279 are classes ("sea", "tributary"): generic
       concepts linked from the text, not individual places -> non_spatial;
    4. otherwise other_geo when the item has coordinates, else unknown.
    """
    p31 = [v["id"] for v in rec.get("P31", [])]
    labels = [classes.get(c, {}).get("label") or "" for c in p31]
    if "Q5" in p31:
        return "non_spatial", labels
    if rec.get("P279") and not rec.get("P625"):
        # a class ("reservoir", "motorway", "provincial park", "Elizabethan Baroque"): a generic
        # concept linked from the text, not an individual place
        return "non_spatial", labels
    # items that are themselves classes ("municipality of Brazil": type of administrative entity)
    if labels and all(re.search(r"\b(type of|class of|order class|metaclass|kind of|category of)\b", l or "", re.I) for l in labels):
        return "non_spatial", labels
    t = None
    for lab in labels:
        t = classify_labels([lab])
        if t:
            break
    if not t:
        sup = []
        for c in p31:
            for sc in classes.get(c, {}).get("P279", []):
                sup.append(classes.get(sc["id"], {}).get("label") or "")
        t = classify_labels(sup)
        if t is None and any(NON_SPATIAL_RX.search(l) for l in labels if l):
            return "non_spatial", labels
    if not t:
        if any(NON_SPATIAL_RX.search(l) for l in labels if l):
            return "non_spatial", labels
        t = "other_geo" if rec.get("P625") else "unknown"
    return t, labels


def is_spatial(rec: dict, ctype: str) -> bool:
    if ctype == "non_spatial":
        # organisations/buildings with coordinates are places too
        return False
    if ctype in ("unknown",):
        return bool(rec.get("P625") or rec.get("P131") or rec.get("P706") or rec.get("P402"))
    return True
