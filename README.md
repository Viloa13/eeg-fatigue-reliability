# Cross-unit EEG reliability audits

Run from the extracted directory with Python 3.11 or 3.12, NumPy 2 and a CUDA-enabled PyTorch installation for model training. CPU analysis and figure generation use the packages in requirements.txt. GPU training uses one RTX 4090. The Windows timing pilot uses Windows process memory counters.

## Offline example

    python -m pip install -r requirements.txt
    python test_release.py

The example uses anonymous unit-level differences from five SEED-VIG and four SADT classifiers, comparing full-session macro-F1 with the source majority. SEED-VIG averages seeds within experiment. SADT averages sessions within subject. These columns support within-dataset inference only. The test also covers signal-window independence, event boundaries, regularized covariance, circular alignment and signed-rank boundaries.

## SEED-VIG

Place the licensed release under SEED-VIG with Raw_Data, EEG_Feature_5Bands and perclos_labels. Obtain access through the SEED project. The following commands prepare the folds and features, fit CPU and GPU models, separate the primary and sensitivity archives and produce score tables. The last two commands perform the expensive 100-replicate retraining check and aggregate the three primary classifiers.

    python seedvig_week1_inventory.py --data SEED-VIG --out artifacts/seedvig_week1/data_and_folds.json
    python prepare_seed.py
    python seedvig_full_classical.py --out artifacts/seedvig_full/cpu
    python seedvig_full_gpu.py --data SEED-VIG --out artifacts/seedvig_full/net
    python split_seed.py
    python seedvig_phase5_audit.py
    python seedvig_return_sensitivity.py
    python seedvig_closeout.py
    python seedvig_phase5_alignment.py
    python seedvig_full_classical.py --out artifacts/seedvig_full/refit_null --shift 1 --shift-stop 100
    python seedvig_refit_summary.py

## SADT

Use the continuous .set files from https://doi.org/10.6084/m9.figshare.6427334.v5 directly under 6427334. The raw integrity comparison uses both identifiers. The modeling indices remove s04_051130m before all splits and keep s05_051120m according to recording metadata. The secondary cohort excludes seven very short prefix references before splitting. The script run_loso.py uses only those indices. Windows with CUDA PyTorch 2.9.1 is the training environment.

    python sadt_prepare.py
    python sadt_duplicate_check.py
    python sadt_prefix_rt.py
    python sadt_coverage.py
    python run_loso.py --cohort 61
    python run_loso.py --cohort 54
    python sadt_verify_v2.py
    python sadt_audit_v2.py 61
    python sadt_followup_v2.py 61
    python sadt_flat_sensitivity_v2.py 61
    python sadt_audit_v2.py 54
    python sadt_followup_v2.py 54
    python sadt_flat_sensitivity_v2.py 54
    python sadt_common_v2.py

The verifier reads sadt_results_61.zip and sadt_results_54.zip in the working directory. Each session resets adaptation. The RT endpoint is natural log seconds. The session's first ten minutes define the behavioral reference for classification even with frozen EEG weights. Codes 0, 1 and 2 indicate ordinary, poor and optimal. Session metrics are averaged per subject. The primary study includes 25 qualified classification subjects and 26 regression subjects. The sensitivity cohort has 25 of each.

## Tables and figures

    python revision_tables_v2.py
    python supplement_tables.py
    python seedvig_threshold_diagnostic.py --workbook artifacts/revision_v2/Tables.xlsx
    python figures.py

Run supplement_tables.py once after revision_tables_v2.py to append the paired feature contrasts, prefix diagnostics and cohort notes. The manuscript supplement Tables.xlsx has 39 sheets including SEED-VIG, SADT, RT54, Same 54 sessions and one aggregate private KSS sheet. The public pipeline generates the 38 public sheets only. SADT.xlsx has 18 sheets for the 61-session primary analysis and its diagnostics. It omits RT54 and matched-cohort contrasts. SEED main averages neural scores over three initializations within each experiment. SEED sensitivity compares the common seed 20261203. Weighted LR is called balancedLR in machine-readable files.

The output directory is artifacts/revision_v2. The offline example estimates paired shifts against the source majority. Pointwise intervals use the conditional signed-rank test. The test for zero improvement and that for a gain above 0.02 are separate. Within a budget the larger suffix probability enters Holm correction over model and method combinations. The two suffixes coincide at 20 minutes. The archive includes no private observations, raw recordings or model weights.

## Supplement S5

From the repository root after SEED-VIG primary prediction export and workbook generation:

    python seed_pairs.py
    python -c "import shutil; shutil.copyfile('artifacts/revision_v2/SADT.xlsx','SADT.xlsx')"
    python S5.py

Alternatively place the supplementary SADT.xlsx and seed_pairs.csv next to S5.py and run the last command. The extraction uses three seeds per experiment and the common qualified set for both ten-minute suffixes. The sessions sheet supplies SADT paired session contrasts. S5_hierarchy.csv reports exploratory REML means, pointwise Wald limits, unadjusted one-sided probabilities and paired bootstrap intervals. S5_design.csv gives single-test planning scenarios for normal paired differences. These summaries leave the signed-rank and joint Holm decisions unchanged.

## Supplement S6

After split_seed.py and the classical fits, run `python seedvig_threshold_diagnostic.py` to write threshold_diagnostic_pairs.csv and threshold_diagnostic_summary.csv under artifacts/seedvig_full. The optional workbook argument above adds SEED threshold diagnostic after the public tables have been assembled.

The full-recording LOEO comparison uses epoch-local features and neural seed 20261203. Among 21 experiments with at most 95% in any class under both definitions, subtract the held-out majority macro-F1 separately under each definition, then subtract the 0.15/0.35 gain from the 0.35/0.70 gain. S6 reports paired HL shifts, pointwise 95% signed-rank intervals and two-sided exact tests against zero with Holm correction over five models. Fig. 6(e,f) retains the source-majority reference.
