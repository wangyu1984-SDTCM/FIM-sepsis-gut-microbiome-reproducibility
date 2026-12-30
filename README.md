# Sepsis gut microbiome reproducibility materials

This repository accompanies the manuscript **Gut bacterial and fungal correlates of organ dysfunction in sepsis and machine learning-guided exploration of procalcitonin** submitted to *Frontiers in Microbiology*.

## What is included

- `scripts/` contains the analysis scripts used for the clinical-target screen, SOFA follow-up, PCT kernel analyses, fungal-weight reconstruction, threshold sensitivity and normalized combined-kernel sensitivity.
- `results/` contains aggregate, machine-readable outputs that underlie the manuscript and Supplementary Tables S10a–S13.
- `metadata/software_versions.json` records the principal Python package versions.

## What is not included

Individual-level clinical metadata, sample-ID mappings, age/sex fields, relative-abundance tables and per-participant prediction errors are not published in this repository. They remain subject to institutional review, participant privacy and applicable data-use restrictions. The raw paired-end ITS1 reads are available through Dryad as stated in the manuscript. Restricted analytical tables can be provided by the corresponding author on reasonable request.

The public result tables are aggregate outputs. They do not contain subject identifiers or row-level clinical values.

## Reproduction

The scripts require the restricted bacterial/fungal abundance tables, clinical metadata, the final 64-sample mapping and the provider sequence-processing report. Those inputs are intentionally referenced through relative paths or the `SEQUENCE_REPORT_ZIP` environment variable and are not included here. A complete reproduction can therefore be run by qualified researchers after obtaining the restricted inputs from the corresponding author.

The outer-fold design, target definitions, abundance representations, kernel normalization and conditional bootstrap definition are documented in the manuscript and Supplementary Table S13. The conditional intervals are descriptive intervals from fixed held-out participant-level errors and do not adjust for candidate selection or repeated retraining.

## Data availability

Please use the corresponding-author contact and institutional restrictions stated in the manuscript for requests for restricted analytical data.
