# tierra_rules.py
# ------------------------------------------------------------
# Cue-word rules for the senses of "tierra" (Week 8: seed lists).
# Defined once here and imported by step5_weak_labels.py and step6_classifier.py.
#
# Categories are grounded in the Real Academia Española (Diccionario de la Lengua Española, s.v. "tierra") and in the academic discourse:
#   PROPIEDAD  owned land 
#   CULTIVO    worked land; kept apart from ownership
#   CUERPO     earth that receives / covers / decomposes bodies 
#   ORIGEN     homeland 
#   MUNDO      the world 
#   SAGRADO    sacred / mother earth 
#   SUELO      ground, floor, earth as building material 
#   MODISMO    idioms 
# ------------------------------------------------------------
import re

# --- the two classes of the classifier --------------------------------------
PROP_CUES = [
    r"\bdueñ", r"\bpatr[oó]n(?:es)?\b", r"\bhacienda", r"\bhacendad", r"\bterratenient", r"\bfinca",
    r"\bpropie", r"\brepart", r"\bejid", r"\bagrari", r"\bherencia", r"\bhered", r"\bparcela",
    r"\blinder", r"\bt[ií]tulos?\b", r"\bescritura", r"\bdespoj", r"\bhect[aá]rea", r"\bcomuner",
    r"\breforma", r"\blatifund", r"\bgamonal", r"\bcacique", r"\bencomiend",
    r"\bcerc(?:o|os|ar|aron|ó|aba|aban|ado|ada|adas|ados)\b", r"\bcerqu", r"\balambrad",
    r"\bcompr(?:a|ó|é|o)", r"\bvend(?:er|ió|ía|e|o|i)", r"\barrend", r"\barriendo", r"\bmedier",
    r"\bpe[oó]n", r"\b(?:mis|sus|tus|nuestras)\s+tierras\b",
]
CUERPO_CUES = [
    r"\benterr", r"\bentierro", r"\bsepult", r"\bsepulcro", r"\bsepelio", r"\btumbas?\b",
    r"\bfosas?\b", r"\bcripta", r"\bcad[aá]ver", r"\bdifunt", r"\bata[uú]d", r"\bcementerio",
    r"\bcamposanto", r"\bpante[oó]n", r"\bosario", r"\bvelorio", r"\bhuesos?\b", r"\besqueleto",
    r"\bcalavera", r"\bgusan", r"\bpodrid", r"\bpodredumbre", r"\bpudr", r"\bmuert[oa]s?\b",
    r"\bmortaja", r"\bamortaj",
    r"\b(?:de)?bajo\s+(?:de\s+)?(?:la\s+)?tierra\b", r"\bech\w*\s+tierra\b",
    r"\b(?:dar|darle|darles|dio|dieron|den|daban)\s+tierra\b",      # DLE: "dar tierra" = bury
    r"\bcomiendo\s+tierra\b",                                          # DLE: "estar comiendo tierra"
    r"\bpaladas?\s+de\s+tierra\b", r"\bcubiert[oa]s?\s+de\s+tierra\b",
]
# Figurative uses of the body cues do not count
FIGURATIVE = re.compile(
    r"\bmuert[oa]s?\s+de\s+(?:hambre|risa|miedo|sed|fr[ií]o|cansancio|sueño|envidia|pena|"
    r"verg[uü]enza|celos|calor|aburrimiento)"
    r"|\bmedi[oa]\s+muert[oa]s?|\bhoras?\s+muertas?|\baguas?\s+muertas?|\bnaturaleza\s+muerta"
    r"|\bletra\s+muerta|\bpunto\s+muerto|\btiempos?\s+muertos?|\bhambre\s+muerta|\btierras?\s+muertas?"
    r"|\bhasta\s+los\s+huesos|\ben\s+los\s+huesos|\bpiel\s+y\s+huesos"
    r"|\bech\w*\s+tierra\s+(?:al\s+asunto|a\s+(?:eso|esto|todo|lo\s+pasado|la\s+cosa|las\s+cosas))"
)

# Figurative uses of the cultivation cues ("sembrar la duda") do not count
FIGURATIVE_CULTIVO = re.compile(
    r"\bsembr\w*\s+(?:la\s+|el\s+)?(?:duda|discordia|terror|miedo|odio|cizaña|p[aá]nico|desconfianza)"
)

# --- senses set aside by rule (not used to train the classifier) -------------
CULTIVO_CUES = [
    r"\bsembr", r"\bsiembr", r"\bcosech", r"\bmilpa", r"\blabr", r"\bcultiv", r"\bsurcos?\b",
    r"\barad[oa]s?\b", r"\bar(?:ar|aba|aban|aron|ó)\b", r"\bbarbech", r"\babon",
    r"\btierras?\s+de\s+(?:labor|labranza|cultivo|riego|temporal|pan\s+llevar)",
]
ORIGEN_CUES = [
    r"\b(?:mi|tu|su|nuestra|vuestra)\s+tierra\b", r"\btierra\s+natal", r"\btierra\s+de\s+uno\b",
    r"\bpaisan", r"\bforaster", r"\bextranjer", r"\bdesterr", r"\bexilio",
    r"\b(?:otras|lejanas|ajenas)\s+tierras\b", r"\btierras?\s+(?:extrañas?|lejanas?|ajenas?)\b",
]
MUNDO_CUES = [
    r"\bcielos?\b", r"\bmundo", r"\buniverso", r"\bplaneta", r"\bcre[oó]\b", r"\bfirmamento",
    r"\bestrellas", r"\bhumanidad", r"\bfaz\s+de\s+la\s+tierra", r"\btoda\s+la\s+tierra\b",
    r"\bla\s+tierra\s+entera", r"\b(?:sobre|en)\s+la\s+tierra\s+(?:hay|había|existe)",
    r"\bm[aá]s\s+\w+\s+(?:sobre|de)\s+la\s+tierra\b",                 # "los más felices sobre la tierra"
]
SAGRADO_CUES = [
    r"\bsagrad", r"\bmadre\s+tierra", r"\btierra\s+madre", r"\bpachamama", r"\bofrend",
    r"\bbendit\w*\s+tierra", r"\btierra\s+bendit",
]
SUELO_CUES = [
    r"\b(?:piso|suelo|patio|calle|calles|camino|pared|paredes|casa|rancho|jacal|adobe)\s+de\s+tierra\b",
    r"\b(?:ca[iyí]\w*|rod\w*|tir\w*|arroj\w*|desplom\w*)\s+(?:a|en|por|sobre)\s+(?:la\s+)?tierra\b",
]
MODISMO_CUES = [
    r"\b(?:ech\w*|vin\w*|viaj\w*)\s+por\s+tierra\b", r"\btierra\s+de\s+nadie",
    r"\b(?:tom|toc)\w*\s+tierra\b", r"\btierra\s+de\s+por\s+medio", r"\ba\s+ras\s+de\s+tierra",
    r"\btierra\s+adentro", r"\btierra\s+firme", r"\b(?:salt|baj|desembarc)\w*\s+a\s+tierra\b",
    r"\bech\w*\s+tierra\s+(?:al\s+asunto|a\s+(?:eso|esto|todo|lo\s+pasado|la\s+cosa|las\s+cosas))",
]

RULES = {"prop": PROP_CUES, "cuerpo": CUERPO_CUES, "cultivo": CULTIVO_CUES, "origen": ORIGEN_CUES,
         "mundo": MUNDO_CUES, "sagrado": SAGRADO_CUES, "suelo": SUELO_CUES, "modismo": MODISMO_CUES}
COMPILED = {k: re.compile("|".join(v)) for k, v in RULES.items()}


def find_cues(name, text):
    if name == "cuerpo":
        text = FIGURATIVE.sub(" ", text)
    if name == "cultivo":
        text = FIGURATIVE_CULTIVO.sub(" ", text)
    return ", ".join(m.group() for m in COMPILED[name].finditer(text))


def assign_label(c):
    """c = dict of booleans, one per rule name: was a cue found in the clause?"""
    own, body = c["prop"], c["cuerpo"]
    if own and body:
        return "AMBAS"                # property and body meet in the same clause
    if c["cultivo"] and body:
        return "AMBAS"                # cultivation and body ("sembrar... huesos")
    if own:
        return "propiedad"
    if body:
        return "cuerpo"               # body cues win over idiom, ground, world...
    for name in ["modismo", "sagrado", "suelo", "cultivo", "origen", "mundo"]:
        if c[name]:
            return name
    return "MAYBE"