# training/

`generate_dataset.py` is the legacy generator of the small fixed 2,100-claim dataset in `data/raw/`. It is kept
only as that dataset's provenance: `research/experiments/legacy_reanalysis.py` re-analyses those files and checks
their SHA-256 against `archive/legacy_unverified/logs/dataset_config.json`.

The served model is trained by `python -m fraudguard.training` (see the top-level README). The legacy demo
pipeline that used to live here (RandomForest baselines, an HGT training script, retraining scheduler) is
available at the tag `hiss-submission-v2`.
