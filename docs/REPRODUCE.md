# Reproducing the experiments

This guide lists the commands behind every experiment in the paper and its supplement. For a short start, see the [README](../README.md). Run all commands from the project folder.

## Replay the saved experiment

The baseline reads candidate IDs from the saved Jev run and saves a checkpoint after each role. Offline mode needs no API keys. It is set with an environment variable.

Linux and macOS:

```bash
export CANDIDATE_RANKING_OFFLINE=true CANDIDATE_RANKING_POOL_THRESHOLD=0.67 CANDIDATE_RANKING_ENSEMBLE_REPEATS=3
export CANDIDATE_RANKING_DEEPSEEK_MODEL=deepseek-flash
```

Windows PowerShell:

```powershell
$env:CANDIDATE_RANKING_OFFLINE = "true"
$env:CANDIDATE_RANKING_POOL_THRESHOLD = "0.67"
$env:CANDIDATE_RANKING_ENSEMBLE_REPEATS = "3"
$env:CANDIDATE_RANKING_DEEPSEEK_MODEL = "deepseek-flash"
```

Then run the commands below. The first one needs the Nomic model, which is downloaded on first use. Add `--replay-pool runs/run-t067-r3` and another run ID to use the saved candidate pools without the model.

```bash
uv run python src/pipeline.py run --run-id run-t067-r3
uv run python src/llm_baseline.py --pool-run runs/run-t067-r3 --out results/llm_baseline_t067 --workers 4
uv run python scripts/audit_inputs.py
uv run python scripts/compare_llm_baseline.py --run runs/run-t067-r3 --baseline-dir results/llm_baseline_t067 --out results/llm_comparison_t067 --n-boot 1000 --seed 0
uv run python scripts/analyze_review.py
```

The current API responses are stored in the committed `api-cache.zip`; phrase embeddings are in `emb-cache/`. Offline mode also disables Langfuse tracing. Cache misses stop with an error instead of sending a request. New API responses are written to a local `api-cache/` folder. Turn offline mode off when running a new experiment that needs new responses.

The review analysis runs locally on the saved inputs and archive. It writes `review_summary.json`, `review_shortlists.csv`, `review_pairs.csv`, and `review_baseline_attempts.csv` under `results/llm_comparison_t067/`. The shortlist file contains raw scores, random expectations, and corrected scores for each role. The pair and attempt files use repository CV IDs and preserve presentation order and response status where applicable. These derived files support numerical replay without redistributing the CV text or raw archive.

## Run a new experiment

Copy `.env.example` to `.env`, add the Jev and DeepSeek API keys, and set the values used in the paper:

```text
CANDIDATE_RANKING_POOL_THRESHOLD=0.67
CANDIDATE_RANKING_ENSEMBLE_REPEATS=3
CANDIDATE_RANKING_OFFLINE=false
```

```bash
uv run python src/pipeline.py run --run-id my-run
```

Use the same run ID to reuse cached requests. To inspect candidate pools first:

```bash
uv run python src/pipeline.py shortlist
```

## Additional experiments

The balanced pilot on the archived corpus used 40 pairs and two requests per order with each prompt. Replay its configuration and aggregate the outputs with:

```bash
uv run python scripts/run_review_experiments.py pair-archived-overall --out results/reviewer_runs/controlled_overall --pair-count 4 --repeats 2 --request-budget 180 --execute
uv run python scripts/run_review_experiments.py pair-archived-rubric --out results/reviewer_runs/controlled_rubric --pair-count 4 --repeats 2 --request-budget 180 --execute
uv run python scripts/compare_controlled_pairs.py --overall results/reviewer_runs/controlled_overall --rubric results/reviewer_runs/controlled_rubric --out results/reviewer_protocol/controlled_pair_summary.json
```

The pilot compares Jev with the saved DeepSeek ordering and with 80 fresh direct DeepSeek choices. Reproduce the latter with `uv run python scripts/collect_matched_reference.py --rubric-run results/reviewer_runs/controlled_rubric --out results/reviewer_runs/direct_deepseek_v41 --request-budget 100`. Add `--direct-reference results/reviewer_runs/direct_deepseek_v41` to the aggregation command above. Keep row-level responses and request journals local under `results/reviewer_runs/`.

The second follow-up sent two fresh criterion requests for each of the 231 archived role–CV observations. Replay this design with `uv run python scripts/run_review_experiments.py reassess-archived --out results/reviewer_runs/fresh_assessment --repeats 2 --request-budget 500 --execute`. Run `uv run python scripts/summarize_reassessment.py --run results/reviewer_runs/fresh_assessment --out results/reviewer_protocol/fresh_assessment_summary.json` to verify agreement and top-five turnover from the journaled results.

Run `uv run python scripts/audit_excerpt_probes.py` to reproduce the archived explicit-negation count and controlled text probes.

The paper uses the live DeepSeek follow-up. Set the API key in the Git-ignored `.env` as `CANDIDATE_RANKING_DEEPSEEK_API_KEY`. The runner uses the official DeepSeek API and defaults to `deepseek-flash`. Reproduce its aggregate data with the following mode and output-directory pairs under `results/reviewer_runs/`.

| Mode | Output directory |
|---|---|
| `compare` | `deepseek_compare` |
| `listwise` | `deepseek_listwise` |
| `refresh` | `deepseek_refresh_indexed` |
| `refresh-original` | `deepseek_refresh_original` |
| `heldout` | `deepseek_heldout` |
| `heldout-probe` | `deepseek_heldout_probe` |

For example, run `uv run python scripts/run_local_review_pilot.py compare --out results/reviewer_runs/deepseek_compare`. For the gate stages, supply the same local Nomic snapshot as in the offline sweep. Run `heldout` before `heldout-probe`, and use `uv run python scripts/export_deepseek_review.py` to publish the aggregates.

For the full-scale matched comparison, run `uv run python scripts/run_full_model_comparison.py` to collect two DeepSeek probability runs and the listwise baseline for all ten pools. Run it with `--gate-expansion --workers 4` to assess the 225 observations added by lowering the gate to 0.64 under both providers. Both modes checkpoint validated requests by role. They use the frozen CV and rubric snapshots and the saved Jev reassessments. Then run `uv run python scripts/summarize_model_comparison.py`, `uv run python scripts/export_public_model_replay.py`, and `uv run python scripts/run_evidence_model_probes.py`. The aggregate comparison, pseudonymized replay, and controlled evidence probes are written to `results/reviewer_protocol/`. To audit the distributed replay without calling either API, run `uv run python scripts/export_public_model_replay.py --verify-only`. The replay contains criterion vectors and listwise presentation order without CV text, private identifiers, or credentials.

To reproduce the matched-fit, workflow-repeat, and coverage checks, run `uv run python scripts/run_matched_fit_comparison.py`, `uv run python scripts/run_full_workflow_repeats.py`, and `uv run python scripts/audit_reviewer_coverage.py`. The workflow repeat uses the same Nomic configuration as the gate sweep. Each script checkpoints API responses and saves its report under `results/reviewer_protocol/`. The gate retention audit uses DeepSeek's ranking within the broadest tested pool as its reference. The excerpt audit gives DeepSeek only the rubric criterion and excerpt and withholds the assigned Jev label.

### Pairwise comparisons near the shortlist cutoff

Run `uv run python scripts/evaluate_shortlist_boundary.py archive` for the offline replay. The `fresh` mode uses the two saved Jev criterion reassessments and sends fresh Jev pair requests. The `heldout` mode uses the 19 CV IDs from the ungated diagnostic and two different postings. It sends Jev assessment and pairwise requests and uses the official DeepSeek API for hard criterion labels, probability scores, and listwise rankings. Each mode writes its plan, request journal where applicable, and summary under `results/reviewer_runs/boundary_<mode>/`. `--request-budget` caps new attempts per invocation. Rerun the same mode to reuse completed requests. Run `uv run python scripts/evaluate_shortlist_boundary.py export` to regenerate `results/reviewer_protocol/shortlist_boundary_summary.json`.

The one- and three-call caps apply per role and repeat to each selector. Margin, variance-scaled margin, and seeded random selection share pair responses when they choose the same pair. The report distinguishes each method's standalone pair budget from actual requests sent. Live journals capture elapsed request time and reported token usage. The endpoint for shortlist agreement is the DeepSeek ordering. The two held-out postings use an ungated cohort because the original gate admitted zero CVs at all three tested thresholds.

Create the rubric-checking template from the 10 frozen postings:

```bash
uv run python scripts/review_protocol.py prepare --out results/reviewer_protocol
```

For each role in `rubrics_to_check.json`, two independent rubric checkers provide their pseudonymous IDs in `checked_by`, fill in `criteria` with `label`, `instructions`, `none`, `partial`, and `strong`, and set `approved` after checking the criteria. Save the completed file as `checked_rubrics.json`. Then generate three shuffled annotation packets and empty voting forms:

```bash
uv run python scripts/review_protocol.py prepare --out results/reviewer_protocol --checked-rubrics results/reviewer_protocol/checked_rubrics.json
uv run python scripts/review_protocol.py score --manifest results/reviewer_protocol/private_manifest.json --votes results/reviewer_protocol/votes_R1.csv results/reviewer_protocol/votes_R2.csv results/reviewer_protocol/votes_R3.csv --out results/reviewer_protocol/human_reference.json
```

Give each independent assessor only their packet and voting form. Packets omit model decisions and gate status for the criterion, shortlist, and pair tasks. Excerpt tasks show the proposed proficiency so assessors can check its support. The current corpus assigns all 100 CVs per role, including CVs outside the original gate. Keep the private manifest and completed vote files with the research team. Use optional `--adjudications` with JSON rows containing `task_id`, `criterion` (empty for shortlist or pair), `label`, `reason`, and an independent `adjudicator` ID. Unresolved shortlist votes require adjudication before computing screening recall. Candidate priority ties and explicit pair ties are preserved. For an independent corpus, add `--dataset-root` pointing to a separate folder containing `cv/` and `job-profile/` to both preparation and model-run commands.

The runner prints the experiment design by default. Add `--execute` to send requests to the configured model providers. `--request-budget` caps new requests per invocation. Repeat the same command to resume from the local SQLite journal. The journal records requested and returned model IDs, UTC timestamps, response IDs, usage, and malformed or failed attempts. The following command previews the pair experiment:

```bash
uv run python scripts/run_review_experiments.py pair --checked-rubrics results/reviewer_protocol/checked_rubrics.json --out results/reviewer_runs/pair
```

Run each scenario in its own directory using the same checked rubrics and dataset. `pair` repeats each presentation order with the same technical-fit rubric for Jev and the human panel. `compare` runs Jev, a structured autoregressive probability scorer, a listwise comparator with overlapping batches and Plackett--Luce aggregation, and a lexical count on shared pools. `fixed` refreshes candidate assessment and tournament outcomes with a fixed checked rubric. `refreshed` regenerates the rubric and repeats gating, assessment, and the tournament. The default threshold sweep is 0.64, 0.67, and 0.70. Results are written after each role and repeat. The gate uses the existing Nomic encoder and phrase cache.

For a gate-only sweep on the frozen rubrics, run `uv run python scripts/run_review_experiments.py gate --out results/reviewer_protocol`. This uses only local model files and outputs the pool IDs and additions or exclusions at each threshold. The supplied sweep used Nomic revision `e9b6763023c676ca8431644204f50c2b100d9aab` with the native Transformers 5 implementation. Set `CANDIDATE_RANKING_NOMIC_REVISION` to the cached encoder revision. When using a local native snapshot with matching Transformers 5 dependencies, set `CANDIDATE_RANKING_NOMIC_NATIVE_SNAPSHOT` to the snapshot directory as well. Keep the encoder setting fixed across a sweep and the corresponding model-comparison runs.

```bash
uv run python scripts/evaluate_review_experiments.py --human results/reviewer_protocol/human_reference.json --experiments results/reviewer_runs/pair results/reviewer_runs/compare results/reviewer_runs/fixed results/reviewer_runs/refreshed --out results/reviewer_protocol/validation.json
```

The evaluator reports criterion and pair calibration against the assessors' vote shares, tie-aware shortlist agreement and gate recall, high-priority exclusions, excerpt audit outcomes, and shortlist turnover. Optional `--verified-groups` takes a separately verified JSON mapping of repository CV IDs to group labels. It reports descriptive error rates only for cells with enough distinct CVs. The human part of this workflow has not been run, so the paper reports no human results.

## Assessment latency and API cost

The [matched benchmark report](../results/reviewer_protocol/assessment_cost_benchmark.json) records request times, token usage, and published rates for 30 matched role–CV observations. The manuscript verifier recalculates the assessment table from those records offline. The peak and off-peak cost estimates apply different rates to the same measured usage.

To run or resume live collection with both provider keys configured, use the following command. The request budget caps new attempts per invocation, and the local journal reuses completed requests.

```bash
uv run python scripts/benchmark_assessment_cost.py --request-budget 85
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `CANDIDATE_RANKING_POOL_THRESHOLD` | `0.70` | Cosine threshold; use `0.67` for the current experiment |
| `CANDIDATE_RANKING_MIN_SKILL_MATCHES` | `5` | Minimum matched skills to enter a pool |
| `CANDIDATE_RANKING_NUM_PARALLEL` | `4` | Concurrent requests |
| `CANDIDATE_RANKING_ENSEMBLE_REPEATS` | `1` | Pairwise repeats; use `3` for the current experiment |
| `CANDIDATE_RANKING_JOB_FILTER` | all roles | Comma-separated role IDs |
| `CANDIDATE_RANKING_MAX_JPS` | all roles | Optional cap for a new run |
| `CANDIDATE_RANKING_MAX_CANDIDATES` | all matching CVs | Optional candidate-pool cap for a new run |
| `CANDIDATE_RANKING_JP_DIR` | `job-profile/` | Job posting folder |
| `CANDIDATE_RANKING_CV_DIR` | `cv/` | CV folder |
| `CANDIDATE_RANKING_RUBRICS_DIR` | `rubrics/` | Saved rubric folder |
