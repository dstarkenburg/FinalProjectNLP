"""Usage: python occurrences.py OUT_DIR
Writes OUT_DIR/occurrences_Jhn.csv : every anchor/control token in the Greek (TR) text of John,
paired with its KJV rendering via the Strong's key (k-th Greek occurrence in a verse <-> k-th KJV chunk)."""
import sys, csv, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from config import ANCHORS, CONTROLS
OUT = Path(sys.argv[1])
G = [r for r in csv.DictReader(open(OUT / "greek_tokens_Jhn.csv", encoding="utf-8")) if r["in_TR"] == "True"]
K = list(csv.DictReader(open(OUT / "kjv_strongs_chunks_Jhn.csv", encoding="utf-8")))
V = {r["verse_id"]: r for r in csv.DictReader(open(OUT / "verses_Jhn.csv", encoding="utf-8"))}
targets = {**{s: ("anchor", l) for s, l in ANCHORS.items()}, **{s: ("control", l) for s, l in CONTROLS.items()}}

kjv_by = collections.defaultdict(list)                  # (verse, strongs) -> [phrases in order]
for k in K: kjv_by[(k["verse_id"], k["strongs"])].append((k["english_phrase"], k["source"], k["chunk_idx"]))
greek_by = collections.defaultdict(list)
for g in G:
    if g["strongs"] in targets: greek_by[(g["verse_id"], g["strongs"])].append(g)

rows = []
for (vid, s), toks in greek_by.items():
    eng = kjv_by.get((vid, s), [])
    for i, g in enumerate(toks):
        grp, label = targets[s]
        rows.append(dict(occ_id=f"{vid}#{g['word_pos']}", verse_id=vid, word_pos=int(g["word_pos"]),
                         group=grp, strongs=s, label=label, greek_surface=g["surface"], lemma=g["lemma"],
                         gloss=g["gloss"], kjv_phrase=eng[i][0] if i < len(eng) else "",
                         key_source=eng[i][1] if i < len(eng) else "",
                         kjv_chunk_idx=eng[i][2] if i < len(eng) else "",
                         key_status="ok" if len(eng) == len(toks) else ("missing" if not eng else "count_mismatch")))
key = lambda r: (int(r["verse_id"].split(".")[1]), int(r["verse_id"].split(".")[2]), r["word_pos"])
rows.sort(key=key)
with open(OUT / "occurrences_Jhn.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
c = collections.Counter((r["group"], r["key_status"]) for r in rows)
print(len(rows), "occurrences;", dict(c))
