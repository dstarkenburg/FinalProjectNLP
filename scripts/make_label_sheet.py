"""Usage: python make_label_sheet.py OUT_DIR  -> OUT_DIR/hand_labels_Jhn.xlsx (100 anchor items, random order, seed 5909)"""
import sys, csv, random, collections, re
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
OUT = Path(sys.argv[1]); rng = random.Random(5909); N = 100; MIN_PER = 4
O = [o for o in csv.DictReader(open(OUT / "occurrences_Jhn.csv", encoding="utf-8")) if o["group"] == "anchor"]
V = {r["verse_id"]: r for r in csv.DictReader(open(OUT / "verses_Jhn.csv", encoding="utf-8"))}
G = collections.defaultdict(list)
for g in csv.DictReader(open(OUT / "greek_tokens_Jhn.csv", encoding="utf-8")):
    if g["in_TR"] == "True": G[g["verse_id"]].append(g)

# stratified sample: >= MIN_PER per anchor, remainder proportional to frequency
by = collections.defaultdict(list)
for o in O: by[o["strongs"]].append(o)
picked = []
for s, occ in by.items(): picked += rng.sample(occ, min(MIN_PER, len(occ)))
rest = [o for o in O if o not in picked]
picked += rng.sample(rest, N - len(picked))
rng.shuffle(picked)               # random order: any prefix you label is itself a random sample

def mark_greek(o):
    return " ".join(f"⟦{g['surface']}⟧" if g["word_pos"] == o["word_pos"] else g["surface"] for g in G[o["verse_id"]])

def mark_kjv(o):
    text, ph = V[o["verse_id"]]["english_KJV"], o["kjv_phrase"]
    if not ph: return text
    # the k-th Greek occurrence of this lemma in the verse maps to the k-th occurrence of the phrase
    k = sum(1 for x in O if x["verse_id"] == o["verse_id"] and x["strongs"] == o["strongs"]
            and int(x["word_pos"]) < int(o["word_pos"]))
    hits = [m.start() for m in re.finditer(re.escape(ph), text)]
    if not hits: return text
    i = hits[min(k, len(hits) - 1)]
    return text[:i] + "⟦" + ph + "⟧" + text[i + len(ph):]

wb = Workbook(); ws = wb.active; ws.title = "labels"
cols = ["item", "verse_id", "anchor", "greek_verse (target in ⟦ ⟧)", "lemma", "gloss", "KJV_verse (Strong's-aligned words in ⟦ ⟧)",
        "KJV_rendering", "key_source", "Douay-Rheims_verse", "Vulgate_verse",
        "ALIGN_OK (y/n)", "KJV_PARITY (0-3)", "DRC_PARITY (0-3, optional)", "notes", "occ_id"]
ws.append(cols)
for i, o in enumerate(picked, 1):
    v = V[o["verse_id"]]
    ws.append([i, o["verse_id"], o["label"], mark_greek(o), o["lemma"], o["gloss"], mark_kjv(o), o["kjv_phrase"],
               o["key_source"], v["english_DRC"], v["latin_vulgate"], "", "", "", "", o["occ_id"]])
widths = [5, 10, 16, 55, 10, 12, 55, 14, 10, 55, 45, 9, 9, 9, 30, 14]
for c, w in zip("ABCDEFGHIJKLMNOP", widths): ws.column_dimensions[c].width = w
for row in ws.iter_rows(min_row=2):
    for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")
for c in ws[1]: c.font = Font(bold=True); c.fill = PatternFill("solid", fgColor="DDEBF7")
for c in "LMN": 
    for r in range(2, N + 2): ws[f"{c}{r}"].fill = PatternFill("solid", fgColor="FFF2CC")
dv1 = DataValidation(type="list", formula1='"y,n"', allow_blank=True); ws.add_data_validation(dv1); dv1.add(f"L2:L{N+1}")
dv2 = DataValidation(type="list", formula1='"0,1,2,3"', allow_blank=True); ws.add_data_validation(dv2); dv2.add(f"M2:N{N+1}")
ws.freeze_panes = "D2"

cb = wb.create_sheet("codebook")
for line in [
    ["Grade each item BEFORE looking at any model scores. Work top to bottom; the order is random, so any prefix is a random sample."],
    [""],
    ["ALIGN_OK", "y = the ⟦bracketed⟧ English words really translate the Greek target word; n = the Strong's key points at the wrong words (write the right ones in notes)"],
    [""],
    ["PARITY scale", "Does the English word, in this verse, carry the sense the Greek word has in this verse?"],
    ["3 = equivalent", "Same sense; a reader of the English gets what the Greek says (e.g. kosmos -> 'world' meaning the human order)."],
    ["2 = close", "Same core sense, but some nuance is added or lost (register, aspect, a theological connotation)."],
    ["1 = shifted", "Related but noticeably different sense (e.g. doxa -> 'honour' where the Greek is about divine glory; agapao/phileo both -> 'love' when the contrast matters)."],
    ["0 = absent/wrong", "Not translated, or the English expresses a different idea."],
    [""],
    ["Tip", "Use a Greek lexicon (BDAG/LSJ; STEPBible.org is free) when unsure. Write a few words in notes for every 0 or 1 - these become your qualitative examples."],
]: cb.append(line)
cb.column_dimensions["A"].width = 18; cb.column_dimensions["B"].width = 120
wb.save(OUT / "hand_labels_Jhn.xlsx")
print(collections.Counter(o["label"] for o in picked).most_common())
