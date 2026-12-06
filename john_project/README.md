# John check-in project

- `check_in_analysis.ipynb` – open in Google Colab (GPU runtime), upload this whole folder as `john_project.zip` when cell 0 asks.
- `data/` – cleaned, verse-aligned tables (built 2026-11-22):
  - `verses_Jhn.csv` – one row per verse: Greek TR, Greek NA, Vulgate, KJV, Douay-Rheims, Reina-Valera
  - `greek_tokens_Jhn.csv` – one row per Greek word (lemma, morphology, Strong's, editions) from STEPBible TAGNT
  - `kjv_tokens_Jhn.csv`, `kjv_strongs_chunks_Jhn.csv` – KJV words / phrases with their Strong's numbers (the answer key)
  - `occurrences_Jhn.csv` – every anchor/control occurrence with its KJV rendering
  - `anchor_candidates_Jhn.csv` – the 217 content lemmas (freq >= 5) the anchors were chosen from
  - `kjv_rendering_diversity_Jhn.csv` – Figure 1 numbers
  - `hand_labels_Jhn.xlsx` – your 100-item labeling sheet (codebook on 2nd tab)
- `scripts/` – `config.py` (pre-registered word lists), `build_data.py` (raw → clean; docstring lists the 3 source repos),
  `occurrences.py`, `rendering_table.py`, `make_label_sheet.py`, `renderings.py`, `xling.py` (embeddings/alignment)

Rebuild from raw data:
```
git clone --depth 1 https://github.com/STEPBible/STEPBible-Data raw/step
git clone --depth 1 https://github.com/kaiserlik/kjv raw/kjv
# scrollmapper/bible_databases: formats/csv/{KJV,DRC,VulgClementine}.csv -> raw/sm/formats/csv/
python scripts/build_data.py raw data Jhn && python scripts/occurrences.py data
python scripts/rendering_table.py data raw/sm/formats/csv/KJV.csv && python scripts/make_label_sheet.py data
```
