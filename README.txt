Data-Efficient Japanese Simplification: Controlled Selection and Cross-Domain Evaluation
Language Resources and Evaluation
Huiqin Tang and Yi Zhu; corresponding author: yi.zhu@creatis.insa-lyon.fr
Repository: https://github.com/avalanchezy/japanese-simplification-selection

Online Resource 1: code, frozen predictions, selection records, annotation guidelines, and expert assessments

This repository contains the six stored output conditions for both evaluation domains
(425 JADOS segments and 11,000 MATCHA Align pairs per condition), including the four
trained conditions and the identity and politeness controls used by the evaluation
entry point. It also includes the four seed-42 training configurations and receipts,
selection IDs and numerical features, all 720 anonymous expert assessments of 180
outputs, the Japanese rating rubric (docs/expert-rating-rubric-ja.md), and the
numerical summaries and qualitative cases. See README.md for formatted instructions,
RELEASE_MANIFEST.json for the complete file list, and LICENSE / DATA_SOURCES_AND_LICENSES.md
for component-level licenses and upstream data provenance.

The original upstream corpus files and pretrained/adapted model weights are not
bundled. Pinned-source downloads and preprocessing reconstruct the corpus partitions.
The public corpus URLs are provided in DATA_SOURCES_AND_LICENSES.md. The supplied
predictions allow all reported output scores to be recomputed without model training.

Python >= 3.10. Run from the repository root:

1. Install data preparation and evaluation dependencies:
   python -m pip install -e ".[japanese,evaluation]" certifi

2. Obtain the exact public corpus revisions and recreate the evaluation inputs:
   python scripts/fetch_p04_assets.py data
   jalab prepare-jados
   python scripts/prepare_matcha.py
   python scripts/restore_p04_selected_subsets.py
   Expected source-group counts: JADOS train 3,358 / valid 401 / test 425;
   MATCHA Align 11,000 rows / 10,869 normalized-source groups;
   Joint, Random and Matched each 1,679 training source groups.

3. Recompute results from the stored outputs and ratings (CPU; no model training):
   python scripts/report_p04_final_empirical.py
   python scripts/report_p04_four_expert_effects.py
   python scripts/report_p04_length_matched_control.py
   Automatic results: runs/p04/final/evaluation/summary.json
   Four-expert results: runs/p04/final-human/four-expert-20260926/summary.json
   Development control: runs/p04/lengthmatch-selection/evaluation/summary.json
   Full automatic bootstrap recomputation uses 2,000 paired evaluation-group draws.
   These are analysis resamples of fixed outputs, not repeated model-training seeds.

4. Optional model reproduction, using one training seed (42) and the existing split:
   python -m pip install -e ".[models,japanese,evaluation]" certifi
   python scripts/fetch_p04_assets.py model
   jalab train configs/p04-sft-s42.json
   jalab train configs/p04-selection-random-s42.json
   jalab train configs/p04-selection-joint-s42.json
   jalab train configs/p04-selection-lengthmatch-s42.json
   Training configurations use the pinned Qwen2.5-1.5B-Instruct revision. The paper
   specifies the LoRA settings and epoch-1 checkpoint selection. For inference,
   scripts/p04_predict.py --help documents the CLI; each frozen output has a matching
   *.config.json and *.metadata.json with the executed settings. Run fresh model
   experiments in a separate copy so the supplied outputs remain available.

5. Optional reconstruction of selection features from the pinned LaBSE model:
   python scripts/prepare_p04_selection.py --download
   python scripts/prepare_p04_length_matched_selection.py
   This recreates train-only features and subsets. It is unnecessary for rescoring
   the stored predictions or restoring the published subset IDs.

Evaluator codes R01-R04 are anonymous. The release copies omit workbook filenames
and worksheet row positions; scores, reasons, text, method mappings, and source IDs
are unchanged. No evaluator names, affiliations, contact details, or consent forms
are included. The Japanese rubric (docs/expert-rating-rubric-ja.md) provides the
evaluation instructions. The sampling manifest documents the source draw. The final
assessment contains four experts' independent ratings of 180 outputs: 720 rating
records and 3,600 A-E numeric scores.

Publication and licensing: publicly hosted at
https://github.com/avalanchezy/japanese-simplification-selection (v1.0.1).
Original author code (excluding src/jalab/sari.py) is licensed under MIT;
src/jalab/sari.py is GPL-3.0-only (EASSE-derived); original documentation, rubric,
and non-corpus records are CC BY 4.0; JADOS-derived text records retain CC BY-SA 4.0;
MATCHA-derived text records retain CC BY-NC-SA 4.0. See LICENSE and
DATA_SOURCES_AND_LICENSES.md for complete terms.
