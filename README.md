# Data-Efficient Japanese Simplification: Controlled Selection and Cross-Domain Evaluation

Official supplementary repository (**Online Resource 1**) for the manuscript:

> **Data-Efficient Japanese Simplification: Controlled Selection and Cross-Domain Evaluation**  
> Huiqin Tang<sup>1,&dagger;</sup> and Yi Zhu<sup>2,&dagger;,*</sup>  
> <sup>1</sup> Changzhou Vocational Institute of Mechatronic Technology, Changzhou, Jiangsu, China ([ORCID](https://orcid.org/0009-0006-4822-3109))  
> <sup>2</sup> CREATIS Lab, INSA Lyon, Villeurbanne Cedex, France ([ORCID](https://orcid.org/0009-0001-1159-6853))  
> &dagger; Equal contribution · \* Corresponding author: `yi.zhu@creatis.insa-lyon.fr`  
> Submitted to *Language Resources and Evaluation* (Springer)

Repository URL: <https://github.com/avalanchezy/japanese-simplification-selection>

---

## Overview

This repository contains the complete implementation, documentation, Japanese expert annotation guidelines, training configurations, selection manifests and features, frozen system outputs, anonymized four-expert assessments, and analysis/visualization scripts supporting the article:

| Component | Location | Description |
|---|---|---|
| Core package & CLI | `src/jalab/` | Data preparation, Joint selection, SARI/chrF evaluation, paired cluster bootstrap, and LoRA training code |
| Reproduction & analysis scripts | `scripts/` | Pinned upstream download, preprocessing, subset restoration, metric recomputation, and four-expert analysis |
| Training configurations | `configs/` | All four seed-42 training configs (`Full SFT`, `Random half`, `Matched`, `Joint half`) |
| Selection manifests & features | `data/processed/p04/`, `runs/p04/selection/`, `runs/p04/lengthmatch-selection/` | Preparation receipts, removed cross-split overlaps, LaBSE/BLEU features, and exact stratum quotas |
| Training receipts | `runs/p04/formal/*/adapter/` | Epoch validation NLL logs, configs, and training receipts (epoch-1 selection) |
| Frozen system outputs | `runs/p04/final/jados/`, `runs/p04/final/matcha/` | All 6 conditions (`plain`, `random`, `lengthmatch`, `joint`, `identity`, `polite`) on 425 JADOS segments and 11,000 MATCHA Align pairs (68,550 rows total) |
| Automatic evaluation summaries | `runs/p04/final/evaluation/` | Corpus SARI (ADD/KEEP/DELETE-F1), chrF, copying/length diagnostics, and 2,000-resample paired bootstrap intervals |
| Expert annotation guidelines | `docs/expert-rating-rubric-ja.md` | Full Japanese five-axis (A–E) evaluation instructions and rubric anchors |
| Anonymized expert assessments | `runs/p04/final-human/` | Source-only sampling manifest, blinded item mapping, all 720 independent ratings (4 experts × 180 outputs; 3,600 A–E scores), and paired-effect synthesis |
| Qualitative examples | `paper/p04/journal-lre/` | Exact source, reference, frozen outputs, and per-expert scores for the illustrative Japanese cases |
| Additional visualizations & technical appendix | `analysis_20261017/` | Figure plotting script, CSV source data, vector figures (PDF/SVG), verified reference records, and Supplementary Analysis TeX/PDF |
| Provenance & licensing | `LICENSE`, `DATA_SOURCES_AND_LICENSES.md`, `LICENSES/`, `RELEASE_MANIFEST.json` | Upstream pinned revisions, component-level licenses, and full file manifest |

Original upstream corpus files (JADOS Wikipedia v0.1.3 and MATCHA) and pretrained/adapted model weights (`Qwen2.5-1.5B-Instruct`, `LaBSE`) are **not** bundled; scripts retrieve the exact pinned upstream revisions from their official public sources. The supplied frozen predictions and expert ratings allow all reported automatic and human evaluation tables to be recomputed on CPU without model retraining.

---

## Quick Start (Python >= 3.10)

Clone this repository and run commands from the repository root:

```bash
git clone https://github.com/avalanchezy/japanese-simplification-selection.git
cd japanese-simplification-selection
```

### 1. Install data preparation and evaluation dependencies

```bash
python -m pip install -e ".[japanese,evaluation]" certifi
```

### 2. Fetch exact public corpus revisions and reconstruct partitions

```bash
python scripts/fetch_p04_assets.py data
jalab prepare-jados
python scripts/prepare_matcha.py
python scripts/restore_p04_selected_subsets.py
```

Expected counts:
- **JADOS segments:** train `3,358` / valid `401` / test `425` source groups
- **MATCHA Align:** `11,000` rows / `10,869` normalized-source groups
- **Selected half-data subsets** (`Joint`, `Random`, `Matched`): `1,679` training source groups each

### 3. Recompute all reported automatic and expert results (CPU, no training)

```bash
python scripts/report_p04_final_empirical.py
python scripts/report_p04_four_expert_effects.py
python scripts/report_p04_length_matched_control.py
```

Output summaries:
- Automatic results: `runs/p04/final/evaluation/summary.json`
- Four-expert results: `runs/p04/final-human/four-expert-20260926/summary.json`
- Development matched-control summary: `runs/p04/lengthmatch-selection/evaluation/summary.json`

*Note:* The 2,000 paired bootstrap draws are evaluation-group resamples of the fixed trained systems (analysis seed `20260925`), not repeated training seeds.

### 4. Recompute distribution and expert-rating figures (optional)

```bash
python -m pip install matplotlib numpy pandas pymupdf
python analysis_20261017/build_visualizations.py
```

### 5. Optional full model retraining (seed 42, fixed split)

Run fresh training experiments in a separate copy of the repository so the supplied frozen outputs and receipts are preserved:

```bash
python -m pip install -e ".[models,japanese,evaluation]" certifi
python scripts/fetch_p04_assets.py model
jalab train configs/p04-sft-s42.json
jalab train configs/p04-selection-random-s42.json
jalab train configs/p04-selection-joint-s42.json
jalab train configs/p04-selection-lengthmatch-s42.json
```

Inference CLI usage is documented via `python scripts/p04_predict.py --help`; every frozen output file has paired `*.config.json` and `*.metadata.json` records specifying the exact executed settings.

### 6. Optional reconstruction of train-only selection features

```bash
python scripts/prepare_p04_selection.py --download
python scripts/prepare_p04_length_matched_selection.py
```

This regenerates the LaBSE cosine and SacreBLEU surface features from the pinned `sentence-transformers/LaBSE` revision. It is not required to rescore the stored outputs or restore the published subsets.

---

## Expert Assessment & Privacy

Evaluator identifiers `R01`–`R04` are anonymous. Released assessment files omit original workbook filenames and worksheet row indices while preserving all numeric scores (`A`–`E`), tags, justifications, source IDs, texts, and method mappings. No evaluator names, affiliations, contact details, or consent forms are included. The full evaluation protocol and Japanese rating rubric are provided in [`docs/expert-rating-rubric-ja.md`](docs/expert-rating-rubric-ja.md).

---

## Licensing & Attribution

This repository uses **component-level licensing** to preserve all upstream corpus and software obligations (see [`LICENSE`](LICENSE) and [`DATA_SOURCES_AND_LICENSES.md`](DATA_SOURCES_AND_LICENSES.md) for full details):

- **Original author code** (`src/jalab/` excluding `sari.py`, `scripts/`, `analysis_20261017/`): **MIT License** (`LICENSES/MIT.txt`)
- **EASSE-derived SARI module** (`src/jalab/sari.py`): **GPL-3.0-only** (`LICENSES/EASSE-GPL-3.0.txt`)
- **Original documentation, annotation guidelines, configs, manifests, and non-corpus-text records**: **CC BY 4.0**
- **JADOS-derived text records/outputs**: **CC BY-SA 4.0** (`LICENSES/JADOS-CC-BY-SA-4.0.txt`)
- **MATCHA-derived text records/outputs**: **CC BY-NC-SA 4.0** (`LICENSES/MATCHA-README.md`)

---

## Citation

See [`CITATION.cff`](CITATION.cff) for machine-readable citation metadata.

```bibtex
@misc{tang-zhu-2026-japanese-simplification-selection,
  author       = {Tang, Huiqin and Zhu, Yi},
  title        = {Data-Efficient Japanese Simplification: Controlled Selection and Cross-Domain Evaluation --- Code, Evaluation Data, and Expert Assessments},
  year         = {2026},
  version      = {1.0.1},
  publisher    = {GitHub},
  howpublished = {Repository},
  url          = {https://github.com/avalanchezy/japanese-simplification-selection}
}
```
