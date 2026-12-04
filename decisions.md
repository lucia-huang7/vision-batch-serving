# Decisions

Note: the earlier decisions.md (D-001 to D-005) was lost on 2026-12-03 when the OneDrive copy of the repo was deleted. Entries D-001 to D-005 below are summaries rebuilt from the session.

## D-001: Run training and AutoML on the Intel Arc XPU
- Date: 2026-12-02
- Status: Accepted
- Context: Machine has an Intel Arc B580 (PyTorch 2.15.0+xpu) and no CUDA GPU; code only handled CUDA and MPS.
- Options considered: CPU-only; shared CUDA GPU host; add XPU support.
- Decision: Add XPU support: `get_device()` returns `xpu` after CUDA; autocast enabled for cuda and xpu; `GradScaler` CUDA-only; XPU synchronize in `automl.py` timing.
- Rationale: Smallest change that uses the local GPU without altering the CUDA path.
- Consequences: Local training works on XPU; XPU timings not comparable to the CUDA host.
- Files affected: src/model.py, src/train.py, src/automl.py (edits were uncommitted and lost with the OneDrive copy; must be reapplied)

## D-002: Virtual environment reuses system XPU torch
- Date: 2026-12-02
- Status: Accepted
- Context: Only Python 3.13 installed; system Python has working torch 2.15.0+xpu.
- Options considered: fresh venv with new torch; venv with `--system-site-packages`.
- Decision: `.venv` with `--system-site-packages`; other requirements installed into it.
- Rationale: Avoids reinstalling the large XPU torch build.
- Consequences: Depends on system torch; Python 3.13 instead of 3.12.
- Files affected: .venv/ (lost; must be recreated)

## D-003: Smoke test passed; AutoML with 15 trials on XPU
- Date: 2026-12-02
- Status: Accepted
- Context: Food-101 downloaded; 512-image smoke run trained on `xpu`.
- Options considered: 12 trials (minimum); 15 trials (README default).
- Decision: `python -m src.automl --trials 15` with defaults.
- Rationale: Margin over the 12-trial requirement.
- Consequences: Winner efficientnet_b0 (trial 13, lr 9.51e-04, wd 2.01e-06, val top-1 0.5333); resnet18 best 0.4733, mobilenet_v3_large best 0.4587. Run took about 2 hours.
- Files affected: reports/automl_results.md, artifacts/automl_best.json, mlruns/ (all lost)

## D-004: Baseline and final training from the AutoML winner
- Date: 2026-12-02
- Status: Accepted
- Context: AutoML winner chosen.
- Options considered: README commands as written; deviate on lr/wd.
- Decision: Baseline: frozen backbone, lr 3e-4, wd 1e-4, 1 epoch, v0.1.0. Final: full fine-tune with AutoML lr/wd, 5 epochs, v1.0.0.
- Rationale: Matches plan and README.
- Consequences: Baseline val top-1 0.411 / macro-F1 0.385. Final val top-1 0.824 / macro-F1 0.824 (met the 70% target and beat the baseline). Checkpoints lost with the OneDrive copy.
- Files affected: artifacts/baseline.pt, artifacts/model.pt (lost)

## D-005: Rerun final training after interruption
- Date: 2026-12-02
- Status: Accepted
- Context: First final run killed after epoch 2 when the session ended; no resume option.
- Options considered: use the epoch-2 checkpoint; rerun from scratch.
- Decision: Rerun from scratch as a detached process.
- Rationale: The cosine schedule must complete for a valid v1.0.0.
- Consequences: About 30 extra minutes.
- Files affected: artifacts/model.pt

## D-006: Move the repo off OneDrive to the local C: drive
- Date: 2026-12-03
- Status: Accepted
- Context: The repo, 5 GB dataset, venv and checkpoints sat inside OneDrive and used up the storage quota. The user deleted the OneDrive copy and recloned to `C:\Users\NJose\Desktop\vision-batch-serving`.
- Options considered: keep on OneDrive with a larger plan; move everything to local disk.
- Decision: Work only from `C:\Users\NJose\Desktop\vision-batch-serving`.
- Rationale: Datasets, models and venvs should not sync to OneDrive.
- Consequences: Data download, venv, XPU edits, AutoML, baseline, final training and evaluation results from 2026-12-02 are gone and must be redone. The `nathan-pipeline` branch is not yet checked out in the new clone.
- Files affected: whole working directory

## D-007: Rebuild pipeline in the new location with one detached driver script
- Date: 2026-12-03
- Status: Accepted
- Context: After D-006 all results were lost. User approved redoing everything.
- Options considered: run each stage by hand; one driver script.
- Decision: Checked out `nathan-pipeline`, reapplied the D-001 XPU edits, rebuilt `.venv` (system-site-packages), and launched `run_pipeline.ps1` as a detached process: data download, AutoML (15 trials), baseline, final, then evaluation (val and once on test) for both models. The script stops at the first failing stage. Progress goes to `pipeline_status.log` and one `.log` per stage.
- Rationale: Survives session restarts, and the test set is scored exactly once per model.
- Consequences: About 3 hours. `run_pipeline.ps1` is untracked and shouldn't be committed.
- Files affected: src/model.py, src/train.py, src/automl.py, run_pipeline.ps1

## D-008: decisions.md is committed and pushed with the repo
- Date: 2026-12-03
- Status: Accepted
- Context: The old rule in the global CLAUDE.md kept `decisions.md` local and never committed. The user wants it in the repository, and the file was already lost once when the working folder was deleted.
- Options considered: keep it local only; commit and push it every time.
- Decision: Always include `decisions.md` in commits and pushes. Never add it to `.gitignore` or `.git/info/exclude`. Updated the last bullet of the "Decision log" section in `C:\Users\NJose\.claude\CLAUDE.md`.
- Rationale: The log is part of the project record, and committing it protects it from loss.
- Consequences: Applies to every repo, not just this one. Supersedes the "personal and local" rule. Scratch files (`.log`, `run_pipeline.ps1`) are still left out of commits unless asked.
- Files affected: C:\Users\NJose\.claude\CLAUDE.md, decisions.md

## D-009: Pipeline results accepted and committed
- Date: 2026-12-03
- Status: Accepted
- Context: Rebuilt pipeline (D-007) finished at 02:53 with all stages exit 0.
- Options considered: commit everything including scratch files; commit only source, reports and decisions.md.
- Decision: Commit the XPU edits, `reports/automl_results.md`, `reports/model_metrics.{md,json}` and `decisions.md`; leave out `run_pipeline.ps1`, logs, data and weights.
- Rationale: Scratch files are machine-local; weights and data are git-ignored.
- Consequences: AutoML winner efficientnet_b0 (val top-1 0.5341). Baseline val/test top-1 0.4048/0.4338; final val/test top-1 0.8222/0.8661, macro-F1 0.8217/0.8656. Test set scored once per model. The 70% target is met and the baseline is beaten.
- Files affected: reports/automl_results.md, reports/model_metrics.md, reports/model_metrics.json, decisions.md

## D-010: Task 4 registration design, on branch nathan-registry
- Date: 2026-12-03
- Status: Accepted
- Context: Plan task 4: semver-tagged registration, `champion` alias, model card, API serving the champion.
- Options considered: register MLflow model flavors; register the existing checkpoint file as a model version; one PR branch for tasks 4 and 5 vs one branch per task.
- Decision: `src/register.py` registers each run's `.pt` artifact as a version of `food101-classifier` (idempotent by semver tag), sets `champion` to the highest semver and generates `MODEL_CARD.md` from `artifacts/automl_best.json` and `reports/model_metrics.json`. `src.model.load_model` honors `MODEL_URI` (e.g. `models:/food101-classifier@champion`), falling back to `MODEL_PATH`. Branches: `nathan-registry` for task 4, then a separate branch for task 5; both PRs into `main` with a merge commit.
- Rationale: The serving and evaluation code already use the checkpoint dict format, so wrapping it in an MLflow flavor would add a conversion for no benefit. Generating the card keeps it in sync with the metrics.
- Consequences: Registry lives in the local sqlite store (`mlruns/`), not the docker-compose MLflow server. Verified: champion resolves to 1.0.0 and `/predict` reports `model_version` 1.0.0. The PR for this branch also shows the commits of PR #11 until it is merged.
- Files affected: src/register.py, src/model.py, tests/test_register.py, MODEL_CARD.md, README.md

## D-011: Task 5 Airflow DAG design, run in WSL, on branch nathan-airflow
- Date: 2026-12-03
- Status: Accepted
- Context: Plan task 5: a DAG with preprocess, AutoML, train, evaluate, register that completes in one run, with a screenshot. Airflow does not run on Windows and Docker Desktop was not running; WSL Ubuntu is available (Python 3.14, no sudo).
- Options considered: Airflow in WSL; Airflow in Docker; PythonOperator tasks vs BashOperator calling the existing CLIs; always-full runs vs a quick mode.
- Decision: Airflow 3.4.0 in WSL (`~/airflow-env`, Python 3.12 via uv) with a separate CPU training env (`~/vision-env`). BashOperator tasks call `python -m src.*` with `FOOD101_PYTHON`. Params: `mode` (`quick` default, `full`) and `out_dir` (default `runs/airflow/<run id>`, gitignored). The first run failed because manual runs have no `ts_nodash`; the run id is used instead.
- Rationale: Reusing the CLIs keeps one code path. A per-run directory keeps the demo run from overwriting the real checkpoints and avoids the test-set-once guard. A full run would repeat about 3 hours of XPU training.
- Consequences: The screenshot run used quick mode on CPU (tiny scores, by design). `full` mode with `out_dir` `.` is untested here. Airflow tests are skipped where Airflow is not installed (including CI).
- Files affected: dags/food101_training.py, tests/test_dag.py, README.md, .gitignore, reports/airflow_dag_run.png

## D-012: Nathan's CONTRIBUTIONS.md row goes on the Task 5 branch
- Date: 2026-12-03
- Status: Accepted
- Context: Plan requires each person to fill in their row with PR links. PRs #11, #12 and #13 are still open.
- Options considered: wait until the PRs merge; fill it in now and mark them open; separate branch and PR for the row.
- Decision: Fill in the row now, listing #5-#7 as merged and #11-#13 as open, committed on `nathan-airflow` so it lands with PR #13.
- Rationale: Avoids a fourth PR for one table row; the row states which PRs are still open instead of claiming them as merged.
- Consequences: Update the open PRs to merged once they are. Only Nathan's row was edited.
- Files affected: CONTRIBUTIONS.md

## D-013: Start a full-mode Airflow run in the background, in its own run directory
- Date: 2026-12-03
- Status: Accepted
- Context: User asked to start full mode in the background; it is not a blocker for the project.
- Options considered: `out_dir` `.` (writes the project artifacts); default per-run directory.
- Decision: Triggered `{"mode": "full"}` with the default `runs/airflow/<run id>` directory.
- Rationale: With `out_dir` `.` the evaluate step would refuse to rescore the test set (guard) and a rerun would overwrite the real checkpoints, reports and registry from the XPU runs.
- Consequences: WSL has no GPU access, so this runs on the CPU and may be very slow or hit the 8-hour `dagrun_timeout`. Nothing in the committed results depends on it. Airflow runs as a background process of this session and stops if the session ends.
- Files affected: runs/airflow/ (git-ignored)

## D-014: Resolve PR #12 and #13 merge conflicts by merging, keeping both README sections
- Date: 2026-12-03
- Status: Accepted
- Context: PR #11 merged and `main` moved ahead (serving, batching, README). #12 and #13 both conflicted with `main` in README.md, and with each other, since each added a section before "Load Testing".
- Options considered: rebase and force-push; merge `origin/main` into each branch; recreate the PRs.
- Decision: Merged `origin/main` into `nathan-registry`, then `origin/nathan-registry` into `nathan-airflow`. Kept every README section (Evaluation and Registry, Airflow Pipeline, Serving API) and added a `MODEL_URI` row to the serving variables table.
- Rationale: The plan forbids rebase and force-push, and merge commits keep the history for grading.
- Consequences: Conflicts are gone; tests pass on the merged branches. Merge #12 first, then #13. `scripts/load_test.py` (not mine) fails `ruff format --check`, but CI only runs `ruff check`.
- Files affected: README.md, decisions.md

## D-015: Register the run's artifact folder as the model version source
- Date: 2026-12-03
- Status: Accepted
- Context: CI (Linux) failed `test_registry_uri_resolves_to_the_champion_checkpoint` on PR #12 with "No such artifact: ''". MLflow cannot download a single local file source on Linux; it worked on Windows only because of the `file:///C:` URI form. Reproduced in WSL.
- Options considered: register the file path (old behavior); register the run's artifact folder; skip the test on Linux.
- Decision: `register_run` uses `run.info.artifact_uri` (the folder) as the version source. `resolve_registry_checkpoint` already picks the `.pt` inside a downloaded folder.
- Rationale: Works on both platforms and with remote artifact stores, and each run's folder holds only its own checkpoint.
- Consequences: Versions already registered on this machine keep their file source and still load (champion verified as 1.0.0). New registrations store the folder.
- Files affected: src/register.py

## D-016: Mark PRs #11 to #13 as merged in CONTRIBUTIONS.md
- Date: 2026-12-03
- Status: Accepted
- Context: The user merged #11, #12 and #13 into `main`; the contributions row still listed them as open (D-012 follow-up).
- Options considered: edit on a branch off `main` with a new PR; wait and batch with other changes.
- Decision: Branch `nathan-contributions` off `origin/main`, change the PR list to all merged (#5, #6, #7, #11, #12, #13) and open a small PR.
- Rationale: The file should only claim completed work, and `main` is now where the row lives.
- Consequences: One more PR for the same row. Only Nathan's row was edited.
- Files affected: CONTRIBUTIONS.md

## D-017: Commit the final model weights to the repository
- Date: 2026-12-04
- Status: Superseded by D-018
- Context: `artifacts/` and `*.pt` are gitignored, so teammates cloning the repo could not serve the trained model; the API fell back to the placeholder.
- Options considered: share the file out of band (Drive or Slack); attach it to a GitHub Release; commit it to the repository.
- Decision: Commit `artifacts/model.pt` (final 1.0.0, EfficientNet-B0, about 16.8 MB) with `git add -f`, leaving `.gitignore` unchanged. Baseline weights and the MLflow registry stay untracked.
- Rationale: The user judged the size acceptable and wanted the model available to everyone from a plain clone.
- Consequences: Every clone carries the weights permanently in history; retraining and committing a new model.pt adds another ~17 MB each time. Later changes to the file need `git add -f` or the existing tracked file is updated normally.
- Files affected: artifacts/model.pt, decisions.md

## D-018: Track all of artifacts/ and mlruns/
- Date: 2026-12-04
- Status: Accepted
- Context: D-017 committed only `model.pt`; the user said to track everything instead.
- Options considered: only `model.pt` (D-017); all of `artifacts/`; `artifacts/` and `mlruns/` with the gitignore rules removed.
- Decision: Remove `/artifacts/`, `/mlruns/` and `*.pt` from `.gitignore` and commit `artifacts/` (33 MB) and `mlruns/` (120 MB, MLflow database and run checkpoints).
- Rationale: The user wants the full set of training outputs available from a clone.
- Consequences: About 150 MB added to history permanently; each retrain adds more. `mlruns/mlflow.db` stores absolute local artifact paths, so `MODEL_URI` still will not resolve on another machine; use `MODEL_PATH`. `/data/`, `/runs/` and logs stay ignored.
- Files affected: .gitignore, artifacts/, mlruns/, decisions.md
