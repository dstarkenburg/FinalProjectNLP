"""Strong's-key rendering diversity: how many different English words translate one Greek lemma."""
import re, math, collections

STOP = set("""the a an of in unto to into with by for from on upon at his her its my thy thine your our their
him them me us you ye he she it i thou they we this that these those which who whom what even also and but
shall will would should may might must can could hath have has had having do did dost doth does be is are was
were been being am not no yet men man time all""".split())
IRREG = {"abode": "abide", "dwelt": "dwell", "feet": "foot", "men": "man", "spake": "speak", "said": "say",
         "saw": "see", "seen": "see", "came": "come", "went": "go", "gave": "give", "given": "give",
         "honour": "honour", "greatly": "great", "shipping": "ship", "lovedst": "love", "loved": "love",
         "continued": "continue", "believed": "believe", "believing": "believe", "abiding": "abide",
         "remaining": "remain", "endureth": "endure"}

def build_vocab(texts):
    return collections.Counter(w for t in texts for w in re.findall(r"[a-z]+", t.lower()))

def lemma(word, vocab):
    w = word.lower()
    if w in IRREG: return IRREG[w]
    for suf in ("edst", "eth", "est", "ed", "es", "s"):  # no -ing: "saying" is a noun
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            stem = w[: -len(suf)]
            for cand in (stem + "e", stem):
                if cand in vocab and cand != w:
                    return cand
    return w

def head_lemma(phrase, vocab):
    """Content word of a Strong's chunk ('he that loveth' -> 'love'); '' if only function words."""
    toks = [t for t in re.findall(r"[a-z]+", phrase.lower()) if t not in STOP]
    return lemma(toks[-1], vocab) if toks else ""

def diversity(lemmas):
    """n tokens, n distinct renderings, normalised entropy (0 = always same word, 1 = maximally varied)."""
    c = collections.Counter(l for l in lemmas if l)
    n = sum(c.values()); k = len(c)
    H = -sum(v / n * math.log(v / n) for v in c.values()) if n else 0.0
    return dict(n=n, n_unresolved=sum(1 for l in lemmas if not l), n_distinct=k,
                norm_entropy=max(0.0, H / math.log(n)) if n > 1 else 0.0,
                top=c.most_common(1)[0][0] if c else "", renderings="; ".join(f"{w}:{v}" for w, v in c.most_common()))
