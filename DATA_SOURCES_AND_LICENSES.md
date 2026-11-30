# Data Sources, Provenance, and Component Licenses

Repository: <https://github.com/avalanchezy/japanese-simplification-selection>

This document records the exact upstream sources, pinned revisions, third-party
licenses, and original-component licenses for the supplementary research
repository accompanying *"Data-Efficient Japanese Simplification: Controlled
Selection and Cross-Domain Evaluation"* (Huiqin Tang and Yi Zhu).

## 1. Upstream Corpora

### JADOS Wikipedia

- **Authors:** Yoshinari Nagai, Teruaki Oka, and Mamoru Komachi.
- **Paper citation:** A Document-Level Text Simplification Dataset for Japanese. *LREC-COLING 2024*, pp. 459–476. <https://aclanthology.org/2024.lrec-main.41/>
- **Repository:** <https://github.com/tmu-nlp/JADOS>
- **Used version:** Wikipedia v0.1.3, commit `feab702ec9fa6cc84e733f10a5f5a97f8bfa5a73`.
- **Data file:** <https://raw.githubusercontent.com/tmu-nlp/JADOS/feab702ec9fa6cc84e733f10a5f5a97f8bfa5a73/data/wikipedia_corpus/wikipedia_v0.1.3.json>
- **Official article split:** <https://raw.githubusercontent.com/tmu-nlp/JADOS/feab702ec9fa6cc84e733f10a5f5a97f8bfa5a73/experiment_dataset_splits/wikipedia_split_info.json>
- **License:** Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0). See `LICENSES/JADOS-CC-BY-SA-4.0.txt`, `LICENSES/JADOS-README.md`, and <https://creativecommons.org/licenses/by-sa/4.0/>.
- **Processing and scope:** Aligned edit/split segments retaining multiple valid references; exclusions of titles, section headings, deleted segments, shared targets, and summarization annotations; removal of exact normalized cross-split overlaps (4 training groups). Official article assignments are retained. Wikipedia article titles remain in the source IDs. The paid Mainichi branch is not used. All JADOS-derived source texts and generated rewrites in this repository retain CC BY-SA 4.0 terms and attribution.

### MATCHA

- **Authors:** Rina Miyata, Hyuga Koretaka, Hiroki Yamauchi, Daiki Yanamoto, Tomoyuki Kajiwara, Takashi Ninomiya, and Yasuhiro Nishiwaki.
- **Paper citation:** MATCHA: Parallel Corpus for Japanese Text Simplification Based on Professionally Simplified Articles. *Journal of Natural Language Processing*, 31(2), 590–609 (2024). <https://doi.org/10.5715/jnlp.31.590>
- **Repository:** <https://github.com/EhimeNLP/matcha>
- **Used revision:** commit `aa39ff6ae98f58c4af6cf2ff3cf73dc8307e7581`.
- **Official files:** `matcha.comp`, `matcha.simp`, `matcha.tag` at that revision.
- **License:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0). See `LICENSES/MATCHA-README.md` and <https://creativecommons.org/licenses/by-nc-sa/4.0/>.
- **Processing and scope:** Retains all 11,000 `Align` pairs out of the 16,000 released pairs; original 1-based line numbers are retained in IDs. Identical NFKC/whitespace-normalized source strings are grouped (10,869 distinct source groups) for paired resampling. MATCHA is used exclusively for external evaluation. All MATCHA-derived source texts and generated rewrites in this repository retain CC BY-NC-SA 4.0 terms and attribution; they are not relicensed under a commercial or blanket software license.

## 2. Third-Party Software Components

### EASSE-Derived SARI Implementation

- **File:** `src/jalab/sari.py`
- **Source:** Adapted from EASSE at commit `6a4352ec299ed03fda8ee45445ca43d9c7673e89`: <https://github.com/feralvam/easse/blob/6a4352ec299ed03fda8ee45445ca43d9c7673e89/easse/sari.py>
- **License:** **GPL-3.0-only**. The original notice and description of modifications are retained in `src/jalab/sari.py`, and the full license text is included in `LICENSES/EASSE-GPL-3.0.txt`.

## 3. Pretrained Model Resources (Not Bundled)

- **`Qwen/Qwen2.5-1.5B-Instruct`**, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`: <https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306>
- **`sentence-transformers/LaBSE`**, revision `836121a0533e5664b21c7aacc5d22951f2b8b25b`: <https://huggingface.co/sentence-transformers/LaBSE/tree/836121a0533e5664b21c7aacc5d22951f2b8b25b>
- Obtain model weights directly from their official Hugging Face repositories under their published license terms; model weights and adapters are not bundled in this repository.

## 4. Original Research Materials (Huiqin Tang and Yi Zhu)

- **Original code** (`src/jalab/` excluding `src/jalab/sari.py`, `scripts/`, and `analysis_20261017/build_visualizations.py`): licensed under the **MIT License** (`LICENSES/MIT.txt`).
- **Original documentation, annotation guidelines, and analytical artifacts** (`README.md`, `README.txt`, `DATA_SOURCES_AND_LICENSES.md`, `docs/expert-rating-rubric-ja.md`, `configs/`, `data/processed/p04/`, `runs/p04/selection/`, `runs/p04/lengthmatch-selection/`, training receipts, aggregate metric summaries, and non-corpus-text CSV/figure assets): licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)** (<https://creativecommons.org/licenses/by/4.0/>).
- **Anonymized expert ratings** (`runs/p04/final-human/`): evaluator scores, anonymized codes (`R01`–`R04`), tags, and written justifications authored during the study are released under **CC BY 4.0**, while embedded JADOS and MATCHA source/output text fields within those records remain governed by **CC BY-SA 4.0** and **CC BY-NC-SA 4.0**, respectively.
- **Combined archive notice:** See root `LICENSE` for the summary of component-level obligations when redistributing the full repository.
