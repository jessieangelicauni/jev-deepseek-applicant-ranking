"""Prepare and score blinded recruitment annotations for the reviewer study."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from common import ROOT
from models import EvaluationCriterion

LABELS = ("none", "partial", "strong")
PAIR_LABELS = ("left", "right", "tie")
EXCERPT_LABELS = ("supports", "weak", "negated", "unrelated", "missing", "paraphrase")
RATERS = ("R1", "R2", "R3")
FIT = (
    "Based on the checked rubric and documented CV evidence, which applicant is the stronger fit? "
    "Use the rubric's definitions consistently. Choose tie when the available evidence supports equal fit."
)


def read(path):
    """Read one JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    """Save data as JSON. The old file is replaced only after the new one is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def identifier(*values):
    """Turn any values into a short fingerprint. The same values give the same fingerprint."""
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()[:24]


def tasks_for_pairs(run_dir, per_role, seed):
    """Pick CV pairs for each role, half of them from around fifth place."""
    by_role = {}
    for path in sorted(run_dir.glob("*/ranking.json")):
        data = read(path)
        role = data["job_profile_id"]
        ranks = {row["candidate_id"]: row["rank"] for row in data["rankings"]}
        eligible = [tuple(key.split("||")) for key in data["metrics"]["pair_winners"]]
        cutoff = [pair for pair in eligible if (ranks[pair[0]] <= 5) != (ranks[pair[1]] <= 5)]
        others = sorted(set(eligible) - set(cutoff))
        random_generator = random.Random(f"{seed}:{role}")
        random_generator.shuffle(cutoff)
        random_generator.shuffle(others)
        first = cutoff[: per_role // 2]
        pairs = first + others[: per_role - len(first)]
        pairs += cutoff[len(first) : len(first) + per_role - len(pairs)]
        by_role[role] = sorted(pairs)
    return by_role


def heldout_pairs(rubrics, candidates, per_role, seed):
    """Pick CV pairs that mention a similar number of skills."""
    from assessment import mentions

    result = {}
    for role, rubric in sorted(rubrics.items()):
        skill_counts = {
            candidate_id: sum(mentions(cv_text, criterion["label"]) for criterion in rubric)
            for candidate_id, cv_text in candidates.items()
        }
        pairs = list(itertools.combinations(sorted(candidates), 2))
        random.Random(f"heldout:{role}:{seed}").shuffle(pairs)
        pairs.sort(key=lambda pair: abs(skill_counts[pair[0]] - skill_counts[pair[1]]))
        result[role] = sorted(pairs[:per_role])
    return result


def checked_rubrics(path, roles):
    """Load the rubrics that at least two people checked and approved."""
    entries = read(path)
    if set(entries) != set(roles):
        raise ValueError("Checked rubrics must cover exactly the selected roles.")
    result = {}
    for role, entry in entries.items():
        checkers = entry["checked_by"]
        if not isinstance(checkers, list) or any(
            not isinstance(person, str) for person in checkers
        ):
            raise ValueError(f"{role}: checked_by must contain a list of assessor IDs.")
        reviewers = {person.strip() for person in checkers if person.strip()}
        if len(reviewers) < 2 or entry.get("approved") is not True:
            raise ValueError(
                f"{role}: require two independent rubric checkers and confirmed approval."
            )
        criteria = [
            EvaluationCriterion.model_validate(criterion).model_dump()
            for criterion in entry["criteria"]
        ]
        names = [criterion["label"].strip().casefold() for criterion in criteria]
        if (
            not names
            or len(set(names)) != len(names)
            or any(
                not all(field_text.strip() for field_text in criterion.values())
                for criterion in criteria
            )
        ):
            raise ValueError(f"{role}: checked rubric has empty or duplicate criteria.")
        result[role] = criteria
    return result


def prepare(output_folder, checked, pair_count, seed, dataset_root=ROOT, audit_size=12):
    """Make the task files and empty voting forms for the human reviewers."""
    from pipeline import load_candidates, load_job_profiles

    run_folder = ROOT / "runs/run-t067-r3"
    jobs = {job.id: job.raw_text for job in load_job_profiles(dataset_root / "job-profile")}
    candidates = {
        candidate.id: candidate.raw_text for candidate in load_candidates(dataset_root / "cv")
    }
    if not jobs or len(candidates) < 5:
        raise ValueError("At least one posting and five CVs are required.")
    if checked is None:
        template = {
            role: {"posting": text, "approved": False, "checked_by": [], "criteria": []}
            for role, text in jobs.items()
        }
        write(output_folder / "rubrics_to_check.json", template)
        return

    rubrics = checked_rubrics(checked, jobs)
    pairs = (
        tasks_for_pairs(run_folder, pair_count, seed)
        if dataset_root.resolve() == ROOT
        else heldout_pairs(rubrics, candidates, pair_count, seed)
    )
    private_tasks = {}
    public_tasks = []

    def add_task(
        kind, role, candidate_ids, details, allowed_answers, criterion_name=None, position=None
    ):
        """Add one task to the private list and to the public list."""
        task_id = identifier(seed, kind, role, candidate_ids, criterion_name)
        private_tasks[task_id] = {
            "kind": kind,
            "role": role,
            "candidates": candidate_ids,
            "criterion": criterion_name,
            "allowed": allowed_answers,
            "position": position,
        }
        public_tasks.append({"task_id": task_id, "kind": kind, "posting": jobs[role], **details})

    for role, rubric in sorted(rubrics.items()):
        for candidate, cv_text in sorted(candidates.items()):
            add_task(
                "criterion", role, [candidate], {"cv": cv_text, "rubric": rubric}, list(LABELS)
            )
            add_task(
                "shortlist",
                role,
                [candidate],
                {
                    "cv": cv_text,
                    "rubric": rubric,
                    "instruction": "Rate overall shortlist priority: 0 = do not shortlist, 1 = possible, 2 = strong priority. "
                    "Equal priorities are allowed across applicants.",
                },
                ["0", "1", "2"],
            )
        for index, pair in enumerate(pairs.get(role, [])):
            if set(pair) <= candidates.keys():
                left, right = pair if index % 2 == 0 else tuple(reversed(pair))
                add_task(
                    "pair",
                    role,
                    [left, right],
                    {
                        "left": candidates[left],
                        "right": candidates[right],
                        "rubric": rubric,
                        "instruction": FIT,
                    },
                    list(PAIR_LABELS),
                )
        assessments_path = run_folder / role / "assessments.json"
        if dataset_root.resolve() == ROOT and assessments_path.exists():
            saved_assessments = read(assessments_path)
            positive_evaluations = [
                (candidate_id, evaluation)
                for candidate_id, value in saved_assessments.items()
                for evaluation in value["evaluations"]
                if evaluation["evidence_strength"] != "none"
            ]
            random_generator = random.Random(f"audit:{seed}:{role}")
            present = [
                (candidate_id, evaluation)
                for candidate_id, evaluation in positive_evaluations
                if evaluation["evidence"]
            ]
            missing = [
                (candidate_id, evaluation)
                for candidate_id, evaluation in positive_evaluations
                if not evaluation["evidence"]
            ]
            for evaluation_group in (present, missing):
                for candidate_id, evaluation in random_generator.sample(
                    evaluation_group, min(len(evaluation_group), audit_size)
                ):
                    add_task(
                        "excerpt",
                        role,
                        [candidate_id],
                        {
                            "cv": candidates[candidate_id],
                            "skill": evaluation["requirement"],
                            "proposed_proficiency": evaluation["evidence_strength"],
                            "excerpt": evaluation["evidence"],
                            "categories": list(EXCERPT_LABELS),
                        },
                        list(EXCERPT_LABELS),
                        criterion_name=evaluation["requirement"],
                        position="present" if evaluation["evidence"] else "absent",
                    )
    study_id = identifier(public_tasks)
    manifest = {
        "id": study_id,
        "tasks": private_tasks,
        "raters": RATERS,
        "rubrics": rubrics,
        "input_digest": identifier(candidates, jobs),
    }
    manifest_path = output_folder / "private_manifest.json"
    if manifest_path.exists() and read(manifest_path)["id"] != study_id:
        raise ValueError("The annotation design changed. Use a new output directory.")
    write(manifest_path, manifest)
    for rater in RATERS:
        assignments = public_tasks.copy()
        random.Random(f"{seed}:{rater}").shuffle(assignments)
        write(
            output_folder / f"packet_{rater}.json",
            {"study_id": study_id, "rater": rater, "tasks": assignments},
        )
        path = output_folder / f"votes_{rater}.csv"
        if not path.exists():
            with path.open("x", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(("study_id", "rater", "task_id", "criterion", "vote"))
                for task in assignments:
                    criteria = (
                        [criterion["label"] for criterion in task["rubric"]]
                        if task["kind"] == "criterion"
                        else [""]
                    )
                    writer.writerows(
                        (study_id, rater, task["task_id"], criterion, "") for criterion in criteria
                    )
    print(f"Prepared {len(public_tasks)} tasks per assessor for {len(jobs)} roles ({study_id}).")


def vote_groups(manifest, paths):
    """Read the voting forms and check that no vote is missing or wrong."""
    tasks = manifest["tasks"]
    expected = set()
    for task_id, task_info in tasks.items():
        rubric = manifest["rubrics"][task_info["role"]]
        criterion_names = (
            [criterion["label"] for criterion in rubric]
            if task_info["kind"] == "criterion"
            else [""]
        )
        expected.update((task_id, criterion_name) for criterion_name in criterion_names)
    votes = defaultdict(dict)
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                vote = row["vote"].strip().lower()
                if not vote:
                    continue
                rater, task_id, criterion_name = row["rater"], row["task_id"], row["criterion"]
                if (
                    row["study_id"] != manifest["id"]
                    or rater not in manifest["raters"]
                    or (task_id, criterion_name) not in expected
                    or vote not in tasks[task_id]["allowed"]
                ):
                    raise ValueError(f"Invalid annotation in {path.name}, task {task_id}.")
                if rater in votes[task_id, criterion_name]:
                    raise ValueError(
                        f"Duplicate annotation for {rater}, task {task_id}, criterion {criterion_name}."
                    )
                votes[task_id, criterion_name][rater] = vote
    missing = sum(
        len(manifest["raters"]) - len(votes[criterion_name]) for criterion_name in expected
    )
    if missing:
        raise ValueError(f"{missing} assessor votes still required.")
    return votes


def summarize_votes(manifest, groups, adjudication=()):
    """Count the votes and find the majority answer for every task."""
    decision_rows = []
    pairs_by_kind = defaultdict(Counter)
    decisions = {(entry["task_id"], entry["criterion"]): entry for entry in adjudication}
    if len(decisions) != len(adjudication) or decisions.keys() - groups.keys():
        raise ValueError("Adjudication contains duplicate or unknown tasks.")
    for (task_id, criterion_name), votes in sorted(groups.items()):
        task_info = manifest["tasks"][task_id]
        counts = Counter(votes.values())
        kind = task_info["kind"]
        for first_vote, second_vote in itertools.combinations(votes.values(), 2):
            pairs_by_kind[kind]["comparisons"] += 1
            pairs_by_kind[kind]["agreements"] += first_vote == second_vote
        winner, winner_count = counts.most_common(1)[0]
        majority = winner if winner_count > len(votes) / 2 else None
        resolution = decisions.get((task_id, criterion_name))
        if resolution and (
            resolution["label"] not in task_info["allowed"]
            or not resolution["reason"].strip()
            or not resolution["adjudicator"].strip()
            or resolution["adjudicator"] in manifest["raters"]
        ):
            raise ValueError(f"Invalid independent adjudication for {task_id}/{criterion_name}.")
        final_label = resolution["label"] if resolution else majority
        decision_rows.append(
            {
                **task_info,
                "task_id": task_id,
                "criterion": criterion_name or task_info["criterion"],
                "votes": votes,
                "vote_distribution": {
                    label: counts[label] / len(votes) for label in task_info["allowed"]
                },
                "majority": majority,
                "reference": final_label,
                "adjudication": resolution,
            }
        )
    return {
        "study_id": manifest["id"],
        "input_digest": manifest.get("input_digest"),
        "checked_rubric": manifest["rubrics"],
        "agreement": {
            kind: {**kind_counts, "rate": kind_counts["agreements"] / kind_counts["comparisons"]}
            for kind, kind_counts in pairs_by_kind.items()
        },
        "decisions": decision_rows,
    }


def shortlist_metrics(scores, priorities, pool, top_count=5):
    """Compute top-k agreement against a tie-aware human shortlist and measure gate recall."""
    if not priorities or not set(scores) <= priorities.keys() or not set(pool) <= priorities.keys():
        raise ValueError("Shortlist scores and pool IDs must refer to annotated applicants.")
    top_count = min(top_count, len(priorities))
    cutoff = sorted(priorities.values(), reverse=True)[top_count - 1]
    if cutoff <= 0:
        return {
            "evaluable": False,
            "reason": f"Fewer than {top_count} endorsed candidates at the evaluated cutoff.",
        }
    count_above_cutoff = sum(value > cutoff for value in priorities.values())
    count_at_cutoff = sum(value == cutoff for value in priorities.values())
    relevance = {
        candidate_id: float(value > cutoff)
        + (top_count - count_above_cutoff) / count_at_cutoff * (value == cutoff)
        for candidate_id, value in priorities.items()
    }
    top_candidates = sorted(scores, key=lambda candidate_id: (-scores[candidate_id], candidate_id))[
        :top_count
    ]
    position_discounts = [1 / math.log2(position + 2) for position in range(top_count)]
    best_possible_gain = sum(
        position_discount * priority
        for position_discount, priority in zip(
            position_discounts, sorted(priorities.values(), reverse=True)
        )
    )
    return {
        "evaluable": True,
        "k": top_count,
        "ranked": len(scores),
        "gate_size": len(pool),
        "precision_at_k": sum(relevance[candidate_id] for candidate_id in top_candidates)
        / top_count,
        "ndcg_at_k": sum(
            position_discount * priorities[candidate_id]
            for position_discount, candidate_id in zip(position_discounts, top_candidates)
        )
        / best_possible_gain,
        "gate_recall_at_k": sum(relevance[candidate_id] for candidate_id in pool) / top_count,
        "priority_two_excluded": sum(
            value == 2 and candidate_id not in pool for candidate_id, value in priorities.items()
        ),
        "reference_cutoff_ties": count_at_cutoff,
    }


def main():
    """Read the options, then prepare the tasks or score the votes."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--checked-rubrics", type=Path)
    build.add_argument("--dataset-root", type=Path, default=ROOT)
    build.add_argument("--pair-count", type=int, default=12)
    build.add_argument("--seed", type=int, default=2026)
    score = commands.add_parser("score")
    score.add_argument("--manifest", type=Path, required=True)
    score.add_argument("--votes", nargs="+", type=Path, required=True)
    score.add_argument("--adjudications", type=Path)
    score.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        if args.pair_count < 1:
            parser.error("Pair count must be positive.")
        prepare(args.out, args.checked_rubrics, args.pair_count, args.seed, args.dataset_root)
    else:
        manifest = read(args.manifest)
        groups = vote_groups(manifest, args.votes)
        resolutions = read(args.adjudications) if args.adjudications else ()
        write(args.out, summarize_votes(manifest, groups, resolutions))


if __name__ == "__main__":
    main()
