import csv,collections,re
FUNC=set("a an the is are was were be been being became become becomes has have had its their it of by with to now also entirely mostly partly partially wholly largely mainly still formerly once officially then and or that which".split())
MAP={}
for w,s in [("border","border"),("bound","bound"),("includ","includ"),("contain","contain"),("encompass","encompass"),("enclos","enclos"),("cross","cross"),("span","span"),("intersect","intersect"),("overlap","overlap"),("extend","extend"),("straddl","straddl"),("locat","locat"),("situat","situat"),("lie","lie"),("lying","lie"),("coterminous","coterminous"),("conterminous","coterminous"),("coincid","coincid"),("coextensive","coextensive"),("adjoin","adjoin"),("abut","abut"),("surround","surround"),("form","form"),("share","share")]:
    MAP[w]=s
def stem(w):
    for p,s in MAP.items():
        if w.startswith(p): return s
    for suf in ("ing","ed","es","s"):
        if len(w)>4 and w.endswith(suf): return w[:-len(suf)]
    return w
BEYOND_NOUNS={"limits","borders","boundaries","bounds"}
def indicators(trigger, pattern):
    ws=re.findall(r"[^\W\d_]+",trigger.lower())
    if pattern=="top_noun_in": ws=ws[-1:]
    if "beyond" in ws: ws=[w for w in ws if w not in BEYOND_NOUNS]   # "beyond the limits/borders of": head word is "beyond"
    return frozenset(stem(w) for w in ws if w not in FUNC) or frozenset([trigger.lower()])

# ---- cardinal family -------------------------------------------------------
# In a cardinal trigger the direction word IS the label (north of -> north_of), so it
# cannot be held out without removing the label from train. What is held out instead
# is the FRAME around it: the remaining words once the direction word, articles,
# "of" and degree adverbs are taken out ("to the north" -> to; "in northern" -> in;
# "on the north side of" -> on, side; "north of" -> <bare>).
CARD_DIR = re.compile(r"^(north|south|east|west)(ern|ernmost|most)?$"
                      r"|^(north|south)-?(east|west)(ern|ernmost)?$")
CARD_FUNC = {"a", "an", "the", "of", "just", "immediately", "directly", "slightly", "further", "far"}
CARD_MAP = {"bordered": "border", "bounded": "bound", "parts": "part", "shores": "shore", "slopes": "slope"}
def cardinal_indicators(trigger, pattern=None):
    ws = re.findall(r"[a-z]+(?:-[a-z]+)?", trigger.lower())
    out = [CARD_MAP.get(w, w) for w in ws if not CARD_DIR.match(w) and w not in CARD_FUNC]
    return frozenset(out) or frozenset(["<bare>"])

if __name__=="__main__":
    D='/home/user/GMT-7403/02_text_to_triplets/data/topological/'
    rows=[r for f in ['train.csv','val.csv','eval.csv'] for r in csv.DictReader(open(D+f))]
    c=collections.Counter((r['relation_label'],indicators(r['trigger'],r['pattern_id'])) for r in rows)
    for (l,s),n in sorted(c.items(),key=lambda x:(x[0][0],-x[1])): print(l,sorted(s),n)
