"""Usage: python rendering_table.py OUT_DIR FULL_KJV_CSV  -> OUT_DIR/kjv_rendering_diversity_Jhn.csv"""
import sys, csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from config import ANCHORS, CONTROLS
from renderings import build_vocab, head_lemma, diversity
OUT = Path(sys.argv[1])
K = list(csv.DictReader(open(OUT / "kjv_strongs_chunks_Jhn.csv", encoding="utf-8")))
voc = build_vocab(r["Text"] for r in csv.DictReader(open(sys.argv[2], encoding="utf-8")))
with open(OUT / "kjv_vocab.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["word", "count"]); w.writerows(sorted(voc.items()))
rows = []
for grp, d in (("anchor", ANCHORS), ("control", CONTROLS)):
    for s, l in d.items():
        r = diversity([head_lemma(k["english_phrase"], voc) for k in K if k["strongs"] == s])
        rows.append(dict(group=grp, strongs=s, label=l, **r))
with open(OUT / "kjv_rendering_diversity_Jhn.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(f"{r['group']:7s} {r['label']:22s} n={r['n']:3d} unres={r['n_unresolved']} distinct={r['n_distinct']} H={r['norm_entropy']:.2f} | {r['renderings']}")
