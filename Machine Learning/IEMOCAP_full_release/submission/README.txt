================================================================================

COM 307 FINAL PROJECT

The Cost of Interpretability in Speech Emotion Recognition (IEMOCAP)

================================================================================



QUESTION

--------

How much UAR (unweighted average recall) do we lose when an interpretable model

replaces a black box for 4-class emotion recognition (neutral, happy+excited,

sad, angry), and does training on the raters' vote distributions (soft labels)

shrink that gap?





HEADLINE RESULT (leave-one-session-out, 3,958 utterances)

---------------------------------------------------------

+-----------------------------+-----------------------------------+-----------------+

| Feature Set                 | Interpretable                     | Black Box (MLP) |

|                             | (<= 20 features / 16 leaves)      |                 |

+-----------------------------+-----------------------------------+-----------------+

| eGeMAPS (88 named features) | 0.500                             | 0.564           |

| WavLM (learned features)    | 0.472                             | 0.679           |

+-----------------------------+-----------------------------------+-----------------+



Black boxes win (H1 supported). Soft labels do not shrink the gap consistently

(H3 not supported). Full numbers, confidence intervals, and limitations are in

the write-up.





================================================================================

WHERE EVERYTHING IS (Matches the assignment's "Submit" list)

================================================================================



1. Code

   Location: src/ (one script per step, m0 to m14; shared helpers in

   src/common/), tests/, config.yaml, requirements.txt



2. Training data and where it came from

   Location: data/ (parsed utterance, vote, and label tables) and features/

   (eGeMAPS tables).

   Source: The audio is the IEMOCAP corpus (USC SAIL lab, Busso et al. 2008,

   https://sail.usc.edu/iemocap/). It is licensed, so it is not included;

   request it from USC.



3. Results: validation and test predictions

   Location: results/m*/

   - Validation: results/m6/ (sanity checks), results/m7/hparams/ (tuning on

     the inner validation session), results/m12/verification.json.

   - Test-set predictions: results/m7/preds/*.parquet (also m9/, m10/): one row

     per test utterance with class probabilities, fold, seed, and true label.



4. Write-ups

   Location:

   - writeup/report.html (open in any browser, easiest)

   - writeup/report.md (same text)

   - writeup/short_report_latex/main.tex (LaTeX source)

   - writeup/full_report_latex/main.tex (LaTeX source)

   - writeup/tables/ (CSV tables)



5. Working log

   Location: PROGRESS.md (every decision and result in order),

   IEMOCAP_PROJECT_PLAN.md (the plan it followed)



* Figures are in figures/.





================================================================================

METHOD IN ONE PARAGRAPH

================================================================================

Features: eGeMAPS (88 named acoustic features from openSMILE) and frozen

WavLM-base-plus embeddings (one layer chosen per fold).



Models: L1 logistic regression (at most 20 features) and a decision tree (at

most 16 leaves) count as "interpretable"; gradient boosting, random forest, and

an MLP are the "black boxes"; an unrestricted L2 logistic regression is a

reference.



Evaluation: Leave-one-session-out (5 folds, so no speaker is in both train and

test), hyperparameters tuned on a held-out training session, paired bootstrap

confidence intervals. Overlapping partner speech is handled by trimming

(policy P2).





================================================================================

EXTRAS CLAIMED (Assignment list)

================================================================================

1. Algorithms not used in earlier projects: a learned speech representation

   (WavLM) and an MLP.

2. Hard-to-access, hard-to-parse data: licensed corpus, label files in several

   formats, overlapping speech, rater votes rebuilt exactly (match rate 1.000).

3. Six algorithms compared on two feature sets.

4. Testing well beyond defaults: feature sets, complexity budgets, L1 and tree

   sweeps, soft labels, overlap policies and padding, with and without speaker

   normalisation, improvised vs scripted.





================================================================================

HOW TO RUN

================================================================================

Run every command from this folder (the one that contains config.yaml).

Python 3.12 was used.



    python3.12 -m venv .venv

    source .venv/bin/activate

    pip install -r requirements.txt





A. Quick check (no dataset needed, about 1 minute)

--------------------------------------------------

    python -m pytest tests



Expect "12 passed". The tests check that no speaker crosses a train/test split,

that preprocessing never sees test rows, that the metrics match hand-computed

values, that label parsing is correct, and that soft-label weights sum

correctly.





B. Reproduce every number without the audio (no dataset needed)

---------------------------------------------------------------

The audio cannot be shared, so this folder ships everything computed from it:

the parsed label tables (data/), the eGeMAPS and WavLM feature matrices for

every audio policy used (features/, about 680 MB), and the test-set predictions

(results/*/preds/). Two levels of reproduction are possible.



  B1. Recompute the statistics, figures, and report from the shipped

      predictions (a few minutes):



      mkdir -p report/tables

      python src/m7_costs.py          # Delta_model, Delta_feature, bootstrap CIs   -> results/m7/costs.json

      python src/m8_price_curves.py   # L1 and tree sweeps on eGeMAPS               -> results/m8/, figures/m8_*

      python src/m9_soft_labels.py    # H3 and H4                                   -> results/m9/, figures/m9_*

      python src/m10_robustness.py    # overlap, padding, speaker-norm, impro/script -> results/m10/, figures/m10_*

      python src/m11_interpret.py     # what the L1 model and the tree learned      -> results/m11/

      python src/m12_report.py        # report + tables + final verification        -> report/report.md, results/m12/verification.json



      Every number in the report is read from results/ by m12_report.py; it

      also re-runs the tests and recomputes three headline numbers

      independently. All checks in results/m12/verification.json should be

      true. The regenerated files match the shipped ones (only the "Generated

      <date>" line differs).



  B2. Retrain every model from the shipped features (hours on CPU):

      This regenerates the predictions themselves. Add --force so the cached

      shipped predictions are overwritten; to keep the originals, copy this

      folder first.



      python src/m6_harness.py                                   # sanity baselines + WavLM layer per fold (results/m6/)

      python src/m7_main_grid.py --force                         # main grid, hard labels (WavLM gradient boosting: ~22 min per fold)

      python src/m7_main_grid.py --soft --force                  # same grid, soft labels

      python src/m7_main_grid.py --policy P0 --models l1lr,tree,mlp --outdir results/m10/P0 --force

      python src/m7_main_grid.py --policy P2 --models l1lr,tree,mlp --nonorm --outdir results/m10/nonorm --force

      python src/m7_main_grid.py --policy P2_pad000 --models l1lr,tree,mlp --outdir results/m10/P2_pad000 --force

      python src/m7_main_grid.py --policy P2_pad025 --models l1lr,tree,mlp --outdir results/m10/P2_pad025 --force



      Then run the B1 commands again. Seeds are fixed (1337, 2024, 7); models

      that use no randomness (logistic regression, trees) reproduce exactly,

      the others to within floating-point differences of the machine and

      library version.





C. Rebuild everything from the raw audio (only if you have the IEMOCAP corpus;

   many hours on CPU)

------------------------------------------------------------------------------

1. Get IEMOCAP from USC and set iemocap_root in config.yaml to the folder that

   contains Session1 ... Session5.

2. Run in this order (each script caches its output; add --force to redo):



    python src/m1_inventory.py            # file inventory and integrity

    python src/m2_labels.py               # parse labels, rebuild the official label

    python src/m3_overlap.py              # overlap from transcripts

    python src/m3_crosstalk.py            # crosstalk detector (fails its own gate, kept for the record)

    python src/m3_policies.py             # policies P0, P1, P2 (writes trimmed audio)

    python src/m4_reliability.py          # rater agreement, human ceiling, soft labels

    python src/m5_features_egemaps.py     # eGeMAPS (about 4 min)

    python src/m5_features_wavlm.py       # WavLM (about 80 min on 8 CPU cores)

    python src/m5_checks.py               # feature checks

    python src/m6_harness.py              # sanity baselines and WavLM layer choice

    python src/m7_main_grid.py            # main grid, hard labels (WavLM gradient boosting is slow, ~22 min per fold)

    python src/m7_costs.py

    python src/m8_price_curves.py

    python src/m7_main_grid.py --soft     # same grid trained on soft labels

    python src/m9_soft_labels.py

    python src/m3_overlap_hist.py

    python src/m10_padding.py 0.0 0.25    # rebuild P2 at other paddings

    python src/m7_main_grid.py --policy P0 --models l1lr,tree,mlp --outdir results/m10/P0

    python src/m7_main_grid.py --policy P2 --models l1lr,tree,mlp --nonorm --outdir results/m10/nonorm

    python src/m7_main_grid.py --policy P2_pad000 --models l1lr,tree,mlp --outdir results/m10/P2_pad000

    python src/m7_main_grid.py --policy P2_pad025 --models l1lr,tree,mlp --outdir results/m10/P2_pad025

    python src/m10_robustness.py

    python src/m11_interpret.py

    python src/m12_report.py



Seeds are fixed (1337, 2024, 7). Small numerical differences from the shipped

results are possible on a different machine or library version.





================================================================================

NOTES

================================================================================

- Shipped features cover everything the models read. Only the per-clip

  extraction caches (wavlm_clips.npy, chunk files) are left out; they are

  needed only by step C.

- src/m14_package.py built this folder from the working project, and

  src/m13_latex.py built the LaTeX sources. They are only needed to repeat

  that packaging.

- LaTeX sources are included but not compiled to PDF; writeup/report.html has

  the same content.