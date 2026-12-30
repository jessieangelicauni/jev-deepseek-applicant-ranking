"""Compare fit definitions with the same pair inputs, choices, and providers."""

import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

from dotenv import dotenv_values

from common import ROOT
from compare_controlled_pairs import journal_summary, paired_ci
from llm_baseline import load_cached_rubric
from pipeline import load_candidates
from review_protocol import read, write
from run_full_model_comparison import MODEL
from run_local_review_pilot import PROBABILITY_CODES
from run_review_experiments import RequestJournal, pair_prompt

RUNS = ROOT / "results/reviewer_runs"
OUT = RUNS / "matched_fit_comparison"
PROTOCOL = ROOT / "results/reviewer_protocol"
LABELS = ("tie", "left", "right")
OVERALL = (
    "Which applicant fits the posting better overall? Consider relevant documented experience, scope, "
    "seniority, recency when evidenced, and technical skill coverage. Choose tie when evidence supports equal fit."
)


def deepseek_probabilities(journal, state, question, tag):
    """Ask DeepSeek for the chance of left, right, and tie."""
    system = (
        f"{question.instructions} The options are {', '.join(LABELS)}. Score those options on the CV evidence. "
        'Return exactly one JSON object such as {"p":"211"}. The three digits represent tie, left, right, '
        "respectively. Each digit is a probability in quarters, and the digits must sum to four."
    )

    def validate(data):
        """Accept only a valid three-digit code and turn it into chances."""
        if not isinstance(data, dict) or set(data) != {"p"} or data["p"] not in PROBABILITY_CODES:
            raise ValueError("Expected one valid three-option probability code.")
        return {label: int(digit) / 4 for label, digit in zip(LABELS, data["p"], strict=True)}

    return journal.chat(system, state, tag, validate)


def role_experiment(role, pairs, cv_texts, keys):
    """Ask both models about every CV pair, using two meanings of "good fit" here."""
    job = load_cached_rubric(role)
    directory = OUT / role
    journal = RequestJournal(directory, MODEL, 60, keys)
    records = []
    try:
        for pair in sorted(pairs):
            for order, (left, right) in enumerate((pair, pair[::-1])):
                state, technical = pair_prompt(job, cv_texts[left], cv_texts[right])
                for fit_definition, question in (
                    ("technical", technical),
                    ("overall", technical.model_copy(update={"instructions": OVERALL})),
                ):
                    deepseek_answer = deepseek_probabilities(
                        journal, state, question, (fit_definition, role, pair, order)
                    )
                    for repeat in range(2):
                        response = journal.jev(
                            state, [question], (fit_definition, role, pair, order, repeat)
                        )[question.key]
                        records.append(
                            {
                                "role": role,
                                "pair": pair,
                                "order": order,
                                "repeat": repeat,
                                "arm": fit_definition,
                                "jev": response["probabilities"],
                                "jev_label": response["label"],
                                "deepseek": deepseek_answer,
                                "deepseek_label": max(LABELS, key=deepseek_answer.__getitem__),
                            }
                        )
    finally:
        journal.close()
    print(f"{role}: controlled fit comparison completed.", flush=True)
    return records, journal_summary(directory)


def summarize(records, archived_scores):
    """Count how often the two models choose the same CV."""
    by_key = {
        (row["role"], tuple(row["pair"]), row["order"], row["repeat"], row["arm"]): row
        for row in records
    }
    if len(by_key) != len(records):
        raise ValueError("Duplicate fit comparison observation.")
    rows_by_definition = {
        fit_definition: [row for row in records if row["arm"] == fit_definition]
        for fit_definition in ("overall", "technical")
    }
    output = {}
    for fit_definition, rows in rows_by_definition.items():
        non_tied = []
        rows_by_gap = defaultdict(list)
        for row in rows:
            pair = row["pair"][::-1] if row["order"] else row["pair"]
            left_score, right_score = (
                archived_scores[row["role"]][candidate_id] for candidate_id in pair
            )
            row["archived_strength_gap"] = abs(left_score - right_score)
            row["archived_winner"] = (
                "tie"
                if abs(left_score - right_score) <= 1e-12
                else "left"
                if left_score > right_score
                else "right"
            )
            gap_group = (
                "tied"
                if row["archived_winner"] == "tie"
                else "close"
                if abs(left_score - right_score) <= 0.05
                else "separated"
            )
            rows_by_gap[gap_group].append(row)
            if row["archived_winner"] != "tie":
                non_tied.append((row, "left" if left_score > right_score else "right"))
        output[fit_definition] = {
            "n_jev": len(rows),
            "n_deepseek": len({(row["role"], tuple(row["pair"]), row["order"]) for row in rows}),
            "match": sum(row["jev_label"] == row["deepseek_label"] for row in rows),
            "mean_jev_selected_probability": mean(row["jev"][row["jev_label"]] for row in rows),
            "jev_brier_vs_deepseek_label": mean(
                sum(
                    (row["jev"][option] - (option == row["deepseek_label"])) ** 2
                    for option in LABELS
                )
                for row in rows
            ),
            "n_non_tied_archive": len(non_tied),
            "jev_agreement_with_non_tied_archive": mean(
                row["jev_label"] == winner for row, winner in non_tied
            ),
            "by_archived_gap": {
                name: {
                    "decisions": len(subset),
                    "match": sum(row["jev_label"] == row["deepseek_label"] for row in subset),
                }
                for name, subset in sorted(rows_by_gap.items())
            },
        }
    difference = defaultdict(list)
    for (role, pair, order, repeat, fit_definition), row in by_key.items():
        if fit_definition == "technical":
            overall_row = by_key[(role, pair, order, repeat, "overall")]
            difference[role, pair].append(
                int(row["jev_label"] == row["deepseek_label"])
                - int(overall_row["jev_label"] == overall_row["deepseek_label"])
            )
    return {"arms": output, "technical_minus_overall_agreement_ci95": paired_ci(difference)}


def main():
    """Run all roles and save the report without the real CV names."""
    from analyze import read_scores_csv

    config = {**dotenv_values(ROOT / ".env"), **os.environ}
    keys = {
        provider: config.get(f"CANDIDATE_RANKING_{provider.upper()}_API_KEY")
        for provider in ("jev", "deepseek")
    }
    if not all(keys.values()):
        raise ValueError("Both provider credentials are required.")
    source = read(RUNS / "controlled_rubric/pairs.json")["records"]
    candidates = {candidate.id: candidate.raw_text for candidate in load_candidates(ROOT / "cv")}
    pairs = defaultdict(set)
    for item in source:
        pairs[item["role"]].add(tuple(item["pair"]))
    with ThreadPoolExecutor(max_workers=6) as executor:
        tasks = [
            executor.submit(role_experiment, role, pairs[role], candidates, keys)
            for role in sorted(pairs)
        ]
        results = [task.result() for task in tasks]
    records = [row for role_records, _ in results for row in role_records]
    public_ids = {
        candidate_id: f"paircv-{number:03d}"
        for number, candidate_id in enumerate(
            sorted({candidate_id for row in records for candidate_id in row["pair"]}), 1
        )
    }
    for row in records:
        row["public_pair"] = [public_ids[candidate_id] for candidate_id in row["pair"]]
    result = summarize(
        records, read_scores_csv(ROOT / "results/llm_baseline_t067/llm_baseline.csv")
    )
    write(OUT / "private_pairs.json", records)
    write(
        PROTOCOL / "matched_fit_comparison.json",
        {
            **result,
            "unique_pairs": sum(map(len, pairs.values())),
            "request_journals": [journal for _, journal in results],
            "observations": [
                {
                    **{
                        field: value
                        for field, value in row.items()
                        if field not in ("pair", "public_pair")
                    },
                    "pair": row["public_pair"],
                }
                for row in records
            ],
        },
    )


if __name__ == "__main__":
    main()
