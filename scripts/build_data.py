"""Build cleaned, verse-aligned Gospel-of-John tables.

Usage: python build_data.py RAW_DIR OUT_DIR [BOOK]
RAW_DIR must contain:
  step/   - git clone https://github.com/STEPBible/STEPBible-Data
  kjv/    - git clone https://github.com/kaiserlik/kjv   (Jhn.json)
  sm/formats/csv/{DRC,VulgClementine}.csv - scrollmapper/bible_databases
"""
import csv, json, re, sys, unicodedata
from pathlib import Path

RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
BOOK = sys.argv[3] if len(sys.argv) > 3 else "Jhn"
CSV_BOOK = {"Jhn": "John", "Mat": "Matthew", "Mar": "Mark", "Luk": "Luke"}[BOOK]
OUT.mkdir(parents=True, exist_ok=True)

def norm_strong(s):
    """'G0746' / 'G746' / 'G3056_A' -> 'G746' (Strong's number without padding/suffix)."""
    m = re.match(r"([GH])0*(\d+)", s.strip())
    return f"{m.group(1)}{m.group(2)}" if m else ""

def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")

# ---------------- 1. Greek tokens from STEPBible TAGNT ----------------
tagnt = next((RAW / "step" / "Translators Amalgamated OT+NT").glob("TAGNT Mat-Jhn*.txt"))
greek_rows = []
line_re = re.compile(rf"^{BOOK}\.(\d+)\.(\d+)(?:\{{[^}}]*\}})?#(\d+)=(\S+)\t")  # e.g. Jhn.7.53{8.1}#01
with open(tagnt, encoding="utf-8") as fh:
    for line in fh:
        m = line_re.match(line)
        if not m:
            continue
        f = line.rstrip("\n").split("\t")
        ch, vs, pos, wtype = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
        greek_field = f[1]                                   # 'λόγος, (logos)'
        gm = re.match(r"(.*?)\s*\((.*)\)\s*$", greek_field)
        surface, translit = (gm.group(1), gm.group(2)) if gm else (greek_field, "")
        # drop punctuation (Unicode category P*/S*) and STEP markup, keep combining marks (iota subscript)
        surface_clean = "".join(ch for ch in surface if not unicodedata.category(ch)[0] in "PSZ"
                                or ch in "\u02BC\u2019")
        dstrong, _, morph = f[3].partition("=")
        lemma, _, gloss = f[4].partition("=")
        alt = f[12].strip() if len(f) > 12 else ""
        greek_rows.append(dict(
            verse_id=f"{BOOK}.{ch}.{vs}", chapter=ch, verse=vs, word_pos=pos,
            word_type=wtype,
            # N = Nestle-Aland (modern critical text), K = Scrivener TR (Greek behind the KJV).
            # Lower case / brackets mark minor or form differences; we keep the token in both cases,
            # so the "TR" text is an approximation where K has a different form of the same slot.
            in_NA=bool(re.search("[Nn]", wtype)),
            in_TR=bool(re.search("[Kk]", wtype)),
            surface=surface_clean, translit=translit,
            lemma=lemma.strip(), lemma_plain=strip_accents(lemma.strip()).lower(),
            strongs=norm_strong(dstrong), alt_strongs=norm_strong(alt) if alt else "",
            morph=morph.strip(), pos_tag=morph.split("-")[0].strip(),
            gloss=gloss.strip(), step_english=f[2].strip(),
            editions=f[5].strip()))

with open(OUT / f"greek_tokens_{BOOK}.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(greek_rows[0]))
    w.writeheader(); w.writerows(greek_rows)

# ---------------- 2. KJV (Strong's-tagged) + Reina-Valera from kaiserlik/kjv ----------------
kj = json.load(open(RAW / "kjv" / f"{BOOK}.json", encoding="utf-8"))[BOOK]
kjv_plain, rv_plain, kjv_chunks, kjv_tail, kjv_parts = {}, {}, [], {}, {}
tag_re = re.compile(r"((?:\[G\d+\])+)")
for chap in kj.values():
    for key, v in chap.items():
        _, ch, vs = key.split("|"); vid = f"{BOOK}.{int(ch)}.{int(vs)}"
        en = v["en"]
        italic_words = re.findall(r"<em>(.*?)</em>", en)      # translator-supplied words
        en = re.sub(r"</?em>", "", en)
        parts = tag_re.split(en)                              # text, tags, text, tags, ...
        kjv_parts[vid] = parts
        plain = re.sub(r"\[G\d+\]", "", en)
        kjv_plain[vid] = re.sub(r"\s+", " ", plain).strip()
        rv_plain[vid] = v.get("sp", "").strip()
        for i in range(0, len(parts) - 1, 2):
            phrase = re.sub(r"[^\w\s'-]", "", parts[i]).strip()
            tags = re.findall(r"G\d+", parts[i + 1])
            for t in tags:
                kjv_chunks.append(dict(verse_id=vid, chunk_idx=i // 2, strongs=norm_strong(t),
                                       english_phrase=phrase, source="tag"))
        tail = re.sub(r"[^\w\s'-]", "", parts[-1]).strip()
        if tail:
            kjv_tail[vid] = (len(parts) // 2, tail)

# ---- 2b. Repair: the scraped KJV drops the Strong's tag on the LAST word(s) of ~99% of verses
#      (e.g. "...have everlasting[G166] life." -- 'life' untagged). We re-attach that tail to the
#      Greek content word (noun/verb/adjective) of the verse that is still unmatched.
#      unique candidate -> source="tail_unique"; several -> last one in Greek word order, source="tail_last".
from collections import Counter
greek_by_verse = {}
for r in greek_rows:
    if r["in_TR"]: greek_by_verse.setdefault(r["verse_id"], []).append(r)
tagged = Counter((c["verse_id"], c["strongs"]) for c in kjv_chunks)
tail_strongs = {}
for vid, (idx, tail) in kjv_tail.items():
    used, cands = Counter(), []
    for g in greek_by_verse.get(vid, []):
        key = g["alt_strongs"] if g["alt_strongs"] and tagged[(vid, g["alt_strongs"])] else g["strongs"]
        used[key] += 1
        if used[key] > tagged[(vid, key)] and re.match(r"^(N|V|A)-", g["morph"]) \
                and not re.search(r"-(P|L|PG|LG)$", g["morph"]):
            cands.append(key)
    if cands:
        tail_strongs[vid] = cands[-1]
        kjv_chunks.append(dict(verse_id=vid, chunk_idx=idx, strongs=cands[-1], english_phrase=tail,
                               source="tail_unique" if len(set(cands)) == 1 else "tail_last"))
kjv_chunks.sort(key=lambda c: (tuple(int(x) for x in c["verse_id"].split(".")[1:]), c["chunk_idx"]))
print("KJV chunk sources:", dict(Counter(c["source"] for c in kjv_chunks)))

with open(OUT / f"kjv_strongs_chunks_{BOOK}.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(kjv_chunks[0]))
    w.writeheader(); w.writerows(kjv_chunks)

# ---- 2c. KJV token table: every English word with the Strong's number(s) of its chunk
EN_TOK = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
kjv_tokens = []
for vid, parts in kjv_parts.items():
    n = 0
    for i in range(0, len(parts), 2):
        if i + 1 < len(parts):
            sl, src = [norm_strong(t) for t in re.findall(r"G\d+", parts[i + 1])], "tag"
        else:
            sl, src = ([tail_strongs[vid]], "tail") if vid in tail_strongs else ([], "untagged")
        for tok in EN_TOK.findall(parts[i]):
            kjv_tokens.append(dict(verse_id=vid, tok_idx=n, token=tok, chunk_idx=i // 2,
                                   strongs=";".join(sl), source=src)); n += 1
with open(OUT / f"kjv_tokens_{BOOK}.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(kjv_tokens[0])); w.writeheader(); w.writerows(kjv_tokens)

# ---------------- 3. Douay-Rheims (Challoner) + Clementine Vulgate ----------------
def load_csv_bible(path):
    d = {}
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["Book"] == CSV_BOOK:
                d[f"{BOOK}.{int(r['Chapter'])}.{int(r['Verse'])}"] = r["Text"].strip()
    return d
drc = load_csv_bible(RAW / "sm/formats/csv/DRC.csv")
vulg = load_csv_bible(RAW / "sm/formats/csv/VulgClementine.csv")

def to_kjv_versification(d):
    """Vulgate/Douay-Rheims number John differently from the KJV/Greek:
       - John 6: Vulg 6:51+6:52 = KJV 6:51, then Vulg 6:n = KJV 6:(n-1) up to 6:72 -> 6:71
       - John 11: Vulg 11:56 = KJV 11:56+11:57 (merged; 11:57 left empty and flagged)"""
    if BOOK != "Jhn":
        return d
    out = {}
    for vid, txt in d.items():
        _, ch, vs = vid.split("."); ch, vs = int(ch), int(vs)
        if ch == 6 and vs == 52:
            out[f"{BOOK}.6.51"] = out.get(f"{BOOK}.6.51", d[f"{BOOK}.6.51"]) + " " + txt; continue
        if ch == 6 and vs == 51:
            out.setdefault(vid, txt); continue
        if ch == 6 and vs > 52:
            vs -= 1
        out[f"{BOOK}.{ch}.{vs}"] = txt
    return out
drc, vulg = to_kjv_versification(drc), to_kjv_versification(vulg)

# ---------------- 4. Verse-aligned table ----------------
from collections import OrderedDict
greek_tr, greek_na = OrderedDict(), OrderedDict()
for r in greek_rows:
    if r["in_TR"]: greek_tr.setdefault(r["verse_id"], []).append(r["surface"])
    if r["in_NA"]: greek_na.setdefault(r["verse_id"], []).append(r["surface"])
all_ids = set(greek_tr) | set(greek_na) | set(kjv_plain) | set(drc) | set(vulg)
key = lambda v: tuple(int(x) for x in v.split(".")[1:])
verses = []
for vid in sorted(all_ids, key=key):
    verses.append(dict(verse_id=vid, chapter=key(vid)[0], verse=key(vid)[1],
                       greek_TR=" ".join(greek_tr.get(vid, [])), greek_NA=" ".join(greek_na.get(vid, [])),
                       latin_vulgate=vulg.get(vid, ""), english_KJV=kjv_plain.get(vid, ""),
                       english_DRC=drc.get(vid, ""), spanish_RV=rv_plain.get(vid, "")))
with open(OUT / f"verses_{BOOK}.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(verses[0]))
    w.writeheader(); w.writerows(verses)

# ---------------- 5. Report ----------------
cols = ["greek_TR", "greek_NA", "latin_vulgate", "english_KJV", "english_DRC", "spanish_RV"]
print(f"verses (union of all sources): {len(verses)}")
for c in cols:
    filled = [v[c] for v in verses if v[c]]
    toks = [t for s in filled for t in re.findall(r"\w+", s.lower())]
    print(f"{c:14s} verses={len(filled):4d} tokens={len(toks):6d} types={len(set(toks)):5d} "
          f"mean_tok/verse={len(toks)/max(1,len(filled)):.1f} missing={[v['verse_id'] for v in verses if not v[c]][:12]}")
print("greek token rows:", len(greek_rows), "| KJV strong's chunks:", len(kjv_chunks))
