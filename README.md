# How Consistent Are Jev and DeepSeek?

Code and data for the paper **"How Consistent Are Jev and DeepSeek? A Rubric-Based Evaluation of Applicant Assessment and Ranking"** by Jessie Angelica, Hasanul Fahmi Zuhri, Rusdianto Roestam, and Muhammad Arief.

Two AI models read the same CVs and judge them with the same rubrics. This project measures how often they agree, how similar their applicant rankings are, and how well each model repeats its own answers.

## Main results

| Question | Result |
|---|---|
| How often do the two models give the same label? | 80.5% of criterion decisions |
| How similar are their rankings? | Mean Spearman correlation of about 0.77 |
| How often does Jev repeat its own label? | 99.0% |
| How often does DeepSeek repeat its own label? | 97.5% |

These numbers describe consistency. They do not show which model picks better applicants.

## How it works

1. **Rubric:** DeepSeek turns each job posting into a list of skills.
2. **Pool:** a local text model keeps the CVs that mention enough of those skills.
3. **Assessment:** Jev and DeepSeek label every skill in every CV as strong, partial, or none.
4. **Ranking:** the labels become scores, and the scores become a ranking.
5. **Comparison:** the scripts compare the two models' labels and rankings.

## Quick start

You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). No API key is needed for these steps.

```bash
git clone https://github.com/jessieangelicauni/jev-deepseek-applicant-ranking.git
cd jev-deepseek-applicant-ranking
uv sync --group dev --group figures

uv run pytest -q                                                      # run the tests
uv run python scripts/verify_manuscript.py                            # check the paper's numbers against the saved results
uv run python scripts/export_public_model_replay.py --verify-only     # recalculate the main comparison
```

To follow the experiment step by step, open [demo_jev.ipynb](demo_jev.ipynb) and select **Run All**. It uses the saved model answers.

[docs/REPRODUCE.md](docs/REPRODUCE.md) lists the commands for every experiment, including new runs with API keys.

## Folders

| Location | Contents |
|---|---|
| `src/` | The ranking pipeline and the DeepSeek baseline |
| `scripts/` | Experiments, analysis, figures, and checks |
| `tests/` | Automated tests |
| `cv/` | 100 synthetic CVs |
| `job-profile/` | Ten job postings used in the paper, and the larger set used for the held-out test |
| `rubrics/` | The saved rubric of each job |
| `runs/run-t067-r3/` | Saved Jev assessments and rankings |
| `results/` | Saved DeepSeek baseline, comparison tables, and additional experiments |
| `api-cache.zip`, `emb-cache/` | Saved model answers and text vectors for offline replay |
| `docs/main.tex` | The paper |
| `docs/iccce-paper.tex` | The same paper in the ICCCE 2027 layout |
| `docs/reviewer-supplement.tex` | The supplement, with the full protocol and detailed tables |

## Data sources

- **CVs:** 100 synthetic CVs from the [EraMatch CV Parsing Benchmark v3.0](https://www.kaggle.com/datasets/anasahmad25/cv-parsing-eramatch).
- **Job postings:** from the [LinkedIn data jobs dataset](https://www.kaggle.com/datasets/joykimaiyo18/linkedin-data-jobs-dataset).

The original terms of these datasets apply to the files in `cv/` and `job-profile/`.

## Citation

Please cite the paper if you use this code or data. [CITATION.cff](CITATION.cff) has the details, and GitHub shows them under **Cite this repository**.

## License

The code in `src/`, `scripts/`, and `tests/` and the demo notebook use the [MIT License](LICENSE). It does not cover the files in `cv/` and `job-profile/`, which follow the terms of their original datasets, or the paper in `docs/`.
