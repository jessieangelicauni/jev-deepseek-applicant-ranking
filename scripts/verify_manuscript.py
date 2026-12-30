"""Check that the numbers written in the paper match the saved results."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from analyze import reliability

PAPER = ROOT / "docs" / "main.tex"
SUPPLEMENT = ROOT / "docs" / "reviewer-supplement.tex"
MAIN_TEX = re.sub(r"(?<!\\)%[^\n]*", "", PAPER.read_text(encoding="utf-8"))
TEX = re.sub(r"(?<!\\)%[^\n]*", "", SUPPLEMENT.read_text(encoding="utf-8"))
OUT = ROOT / "results" / "llm_comparison_t067"


def read_rows(name):
    """Read a result CSV file as a list of rows."""
    with (OUT / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def table_text(label, tex):
    """Return the LaTeX text of one table."""
    return tex.split(r"\label{" + label + "}", 1)[1].split(r"\end{table", 1)[0]


def values(label, prefix, tex=TEX):
    """Return the numbers in one row of a table in the paper."""
    found = [
        line
        for line in table_text(label, tex).splitlines()
        if line.partition("&")[0].strip() == prefix
    ]
    assert len(found) == 1, (label, prefix)
    return [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", found[0].split("&", 1)[1])]


def display(value):
    """Round a number to two decimals, as the paper shows it."""
    return float(f"{float(value):.2f}")


def check_manuscript_sections():
    """Check that the supplement still explains every step of the method."""
    literature = TEX.split(r"\section{Literature Review}", 1)[1].split(r"\section{Methodology}", 1)[
        0
    ]
    method = TEX.split(r"\section{Methodology}", 1)[1].split(
        r"\section{Results and Discussion}", 1
    )[0]
    assert re.findall(r"\\subsection\{([^}]+)\}", method) == [
        "Pipeline Overview",
        "Local Rubric Extraction",
        "Applicant Pool",
        "Structured Assessment via Jev",
        "Probability-Weighted Criterion Score",
        "Tie-Cluster Formation",
        "Tier-Gated Pairwise Tournament",
        "Experimental Setup",
    ], "reference paper's eight method subsections changed"
    for detail in (
        "Hosted Jev assessment interface",
        "Published Kev Choice architecture",
        "training targets undisclosed",
        "refWolfe",
        "refKev",
        "refConfidence",
        r"\label{fig_jev}",
        r"Figure~\ref{fig_jev}",
    ):
        assert detail in literature, ("Jev interface or Kev architecture missing", detail)
    assert r"Table~\ref{tab_gap}" in literature
    for detail in (
        "hosted",
        "one Jev assessment call",
        "full raw CV text",
        "retrieves a CV segment",
        "0.67",
        "0.05",
        "0.0125",
        "g_-/3",
        "cluster's top score",
    ):
        assert detail in method, ("reference method content missing", detail)
    print("PASS: documented Jev interface, Kev architecture, and eight method subsections.")


def check_reported_metrics(ranking):
    """Check the ranking scores and pair counts written in the supplement."""
    supplement = json.loads((OUT / "manuscript_supplement.json").read_text(encoding="utf-8"))
    for path, expected in supplement["source_sha256"].items():
        source = (ROOT / path).read_bytes()
        if Path(path).suffix == ".py":
            # Git can check out the source script with CRLF on Windows.
            source = source.replace(b"\r\n", b"\n")
        assert hashlib.sha256(source).hexdigest() == expected, ("supplement source changed", path)

    results = TEX.split(r"\section{Results and Discussion}", 1)[1].split(
        r"\section{Conclusion}", 1
    )[0]
    for metric, phrase in (
        ("spearman", "from {hard} to {prob}"),
        ("kendall_tau", "{hard} for top-label scoring and {prob} for probability weighting"),
    ):
        hard = float(ranking["jev_hard", metric]["mean"])
        prob = float(ranking["jev_prob", metric]["mean"])
        assert phrase.format(hard=f"{hard:.2f}", prob=f"{prob:.2f}") in results, metric
    for label, metric in (("nDCG@5", "ndcg@5_cc"), ("Precision@5", "p@5_cc")):
        expected = [
            round(float(ranking[method, metric]["mean"]), 3)
            for method in ("jev_hard", "jev_prob", "jev_final")
        ]
        assert values("tab_shortlist", label) == expected, label
    differences = {(row["other"], row["metric"]): row for row in read_rows("paired_diff.csv")}
    for variant, phrase in (("jev_hard", "a difference of"), ("jev_final", "score by")):
        difference = differences[variant, "spearman"]
        delta, lower, upper = (
            f"{float(difference[field]):.3f}" for field in ("diff", "ci_lo", "ci_hi")
        )
        assert f"{phrase} {delta}" in results
        assert rf"$[{lower},\,{upper}]$" in results

    diagnostic = supplement["pairwise"]
    assert (
        f"{diagnostic['n_decisions']:,} repeat decisions for {diagnostic['n_unique_role_pairs']:,} pairs"
        in results
    )
    assert (
        rf"selected-option probability is {100 * diagnostic['mean_probability']:.1f}\%" in results
    )
    assert rf"agrees with DeepSeek in {100 * diagnostic['agreement']:.2f}\%" in results
    assert len(diagnostic["bins"]) == 5
    assert all(
        bin_data["mean_probability"] > bin_data["agreement"] for bin_data in diagnostic["bins"]
    )
    assert f"expected calibration error of {diagnostic['ece']:.3f}" in results
    within_cluster = supplement["within_cluster_pairs_per_repeat"]
    possible = supplement["all_possible_role_pairs_per_repeat"]
    assert rf"from {possible:,} for full round-robin comparison to {within_cluster:,}" in results
    assert rf"a reduction of {100 * (1 - within_cluster / possible):.1f}\%" in results
    print("PASS: ranking, shortlist, pairwise confidence, and request counts match saved results.")


def check_reported_variance(source_metrics):
    """Check how much the saved Jev answers vary."""
    criterion_variances = []
    selection_variances = {True: [], False: []}
    for job, metrics in source_metrics.items():
        path = ROOT / "runs" / "run-t067-r3" / job / "assessments.json"
        assessments = json.loads(path.read_text(encoding="utf-8"))
        for assessment in assessments.values():
            for evaluation in assessment["evaluations"]:
                probs = evaluation["probabilities"]
                assert set(probs) == {"strong", "partial", "none"}
                assert all(0 <= p <= 1 for p in probs.values())
                assert math.isclose(sum(probs.values()), 1)
                mean = probs["strong"] + 0.5 * probs["partial"]
                criterion_variances.append(probs["strong"] + 0.25 * probs["partial"] - mean**2)

        for pair, winners in metrics["pair_winners"].items():
            first, second = pair.split("||")
            probabilities = metrics["pair_confidences"][pair]
            assert len(winners) == len(probabilities) == 3
            assert set(winners) <= {first, second}
            assert all(0.5 <= p <= 1 for p in probabilities)
            oriented = [
                p if winner == first else 1 - p for winner, p in zip(winners, probabilities)
            ]
            selection_variances[len(set(winners)) == 1].append(statistics.pvariance(oriented))

    assert len(criterion_variances) == 5157
    assert f"is {statistics.mean(criterion_variances):.5f} (Eq." in TEX
    stable, changed = selection_variances[True], selection_variances[False]
    assert f"Across the {len(stable) + len(changed):,} within-role applicant pairs" in TEX
    assert (
        f"the mean within-pair probability variance across three repeats is {statistics.mean(stable + changed):.5f}"
        in TEX
    )
    assert f"{statistics.mean(stable):.5f} for the {len(stable):,} pairs" in TEX
    assert f"{statistics.mean(changed):.5f} for the {len(changed):,} pairs" in TEX
    print("PASS: criterion and pairwise repeat variances match the frozen Jev responses.")


def check_review_results(names):
    """Check the tables made for the review."""
    review = json.loads((OUT / "review_summary.json").read_text(encoding="utf-8"))
    assert review["unique_cv"] == 81
    assert review["cache"]["pair_full_vector"] == 2616
    assert review["cache"]["baseline_valid_attempt_1"] == 229
    assert review["cache"]["baseline_valid_attempt_2"] == review["cache"]["baseline_invalid"] == 2
    assert review["cache"]["rubric_payload_verified"] == 10
    budget = dict(
        zip(
            ("lexical", "hard", "prob", "r1", "r2", "r3", "pooled"),
            (
                "Lexical count",
                "Top label",
                "Probability",
                "Single run 1 (default)",
                "Single run 2",
                "Single run 3",
                "Pooled runs 1--3",
            ),
        )
    )
    for method, name in budget.items():
        expected = review["mean"][method]
        assert values("tab_review_budget", name)[:5] == [
            float(f"{expected[key]:.3f}")
            for key in ("spearman", "ndcg@5", "p@5", "ndcg@5_cc", "p@5_cc")
        ], method
    for role, entry in review["roles"].items():
        assert values("tab_cluster_review", names[role]) == [
            float(f"{entry['delta_rho']:.9f}"),
            *entry["clusters"],
            entry["pairs"],
            *entry["top_five_replaced"],
        ], role
    for entry in review["pairwise"]["bins"]:
        right = "]" if entry["hi"] == 1 else ")"
        label = f"$[{entry['lo']:.2f},{entry['hi']:.2f}{right}$"
        assert values("tab_probability_bins", label) == [
            entry["n"],
            *[display(100 * v) for v in entry["probability"] + entry["agreement"]],
        ], label
    matched = review["pairwise"]["matched_rubric"]
    assert sum(matched.values()) == 734
    assert (
        f"agrees with DeepSeek on {matched['agree']} pairs, disagrees on {matched['disagree']}"
        in TEX
    )
    strict_pairs = matched["agree"] + matched["disagree"]
    assert (
        rf"{100 * matched['agree'] / strict_pairs:.2f}\% agreement across the {strict_pairs} pairs"
        in TEX
    )
    pair_records = read_rows("review_pairs.csv")
    attempts = read_rows("review_baseline_attempts.csv")
    assert len(pair_records) == 2616 and len(attempts) == 233
    assert sum(row["reference_non_tied"] == "False" for row in pair_records) == 414
    assert all(row["response_status"] == "valid_full_vector" for row in pair_records)
    assert sum(row["response_status"] == "invalid_format" for row in attempts) == 2
    assert len(read_rows("review_shortlists.csv")) == len(names) * len(budget)
    print(
        "PASS: review tables, data coverage, shortlist variants, pair bins, and response audit match replay outputs."
    )


def check_gate_sweep(names):
    """Check how many candidates pass each skill filter."""
    sweep = json.loads(
        (ROOT / "results/reviewer_protocol/gate_sweep.json").read_text(encoding="utf-8")
    )
    thresholds = ("0.64", "0.67", "0.7")
    assert set(sweep["roles"]) == set(names)
    totals = [0, 0, 0]
    additions = exclusions = 0
    for role, data in sweep["roles"].items():
        assert data["n_cvs"] == 100
        low, middle, high = [data["thresholds"][threshold] for threshold in thresholds]
        pools = [set(entry["pool"]) for entry in (low, middle, high)]
        assert pools[2] <= pools[1] <= pools[0]
        archived = json.loads(
            (ROOT / "runs/run-t067-r3" / role / "ranking.json").read_text(encoding="utf-8")
        )
        assert pools[1] == {row["candidate_id"] for row in archived["rankings"]}
        counts = [len(pool) for pool in pools]
        assert values("tab_gate_sweep", names[role]) == counts
        totals = [total + count for total, count in zip(totals, counts)]
        additions += len(pools[0] - pools[1])
        exclusions += len(pools[1] - pools[2])
    assert values("tab_gate_sweep", r"\textbf{Total}") == totals
    assert (
        f"admits {additions} additional" in TEX
        and f"excludes {exclusions} of the original {totals[1]}" in TEX
    )
    print("PASS: all gate sizes and 0.67 pool IDs match the frozen experiment and offline sweep.")


def check_controlled_pairs():
    """Check the experiment that shows the same CV pairs in both orders."""
    summary = json.loads(
        (ROOT / "results/reviewer_protocol/controlled_pair_summary.json").read_text(
            encoding="utf-8"
        )
    )
    for key, name in (("overall", "Overall fit"), ("rubric", "Technical rubric")):
        results = summary["repeatability"][key]
        amounts = []
        for metric in ("same", "swapped", "same_minus_swapped"):
            estimate = results[metric]
            rate = estimate.get("agreement", estimate.get("agreement_difference"))
            amounts += [
                display(100 * number) for number in [rate, *estimate["agreement_cv_bootstrap_ci95"]]
            ]
        assert amounts == values("tab_controlled_pair", name)
        attempts = summary["journal"][key]["attempts_by_status"]
        assert attempts == [{"model": "jev-1.14.0", "status": "ok", "count": 160}]
    assert summary["pairs"] == 40 and summary["reference_tied_pairs"] == 5
    assert all(summary[k]["n"] == 140 for k in ("overall", "rubric"))
    assert all(rf"{100 * summary[k]['agreement']:.2f}\%" in TEX for k in ("overall", "rubric"))
    print("PASS: the balanced A/B pilot matches all 320 live requests and the published intervals.")


def check_fresh_assessment():
    """Check the experiment that scores every CV again."""
    summary = json.loads(
        (ROOT / "results/reviewer_protocol/fresh_assessment_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["journal"]["attempts_by_status"] == [
        {"model": "jev-1.14.0", "status": "ok", "count": 462}
    ]
    matched, compared = summary["criterion_matches"], summary["criterion_comparisons"]
    assert (
        rf"agree on {matched:,} of {compared:,} criterion labels ({100 * matched / compared:.2f}\%)"
        in TEX
    )
    assert (
        rf"$\tau_b$ between their probability-only rankings is {summary['mean_kendall_tau_b']:.3f}"
        in TEX
    )
    changed = {
        name: row["between_fresh_runs"][0]["new_top_five_members"]
        for name, row in summary["roles"].items()
        if row["between_fresh_runs"][0]["new_top_five_members"]
    }
    assert changed == {"full-stack-ai-engineer": 1, "systems-infrastructure-engineer": 2}
    assert summary["roles_with_changed_top_five"] == len(changed)
    print("PASS: fresh criterion repeatability and shortlist turnover match the 462 live requests.")


def check_deepseek_review():
    """Check the experiments that use DeepSeek."""
    audit = json.loads(
        (ROOT / "results/reviewer_protocol/deepseek_review_summary.json").read_text(
            encoding="utf-8"
        )
    )
    prediction = audit["comparators"]["output"]
    permutation = audit["direct_listwise"]["output"]
    roles = ("cloud-engineer", "data-analyst")
    for shown, method in (
        ("Jev probability", "jev_probability"),
        ("DeepSeek criterion", "deepseek_criterion"),
        ("DeepSeek joint scores", "deepseek_listwise"),
        ("DeepSeek permutation", "permutation"),
        ("Lexical", "lexical"),
    ):
        expected = []
        for role in roles:
            scores = (
                permutation[role]["metrics"]
                if method == "permutation"
                else prediction[role]["metrics"][method]
            )
            expected.extend(float(f"{scores[metric]:.3f}") for metric in ("ndcg@5", "p@5"))
        assert values("tab_api_baseline", shown) == expected, shown
    model_reference = audit["matched_reference"]
    assert (
        f"agrees with direct DeepSeek judgments on {model_reference['agreement_count']} of {model_reference['jev_responses']}"
        in TEX
    )
    assert model_reference["journal"]["attempts_by_status"] == [
        {"model": "deepseek-flash", "status": "ok", "count": model_reference["reference_requests"]}
    ]
    workflow = audit["workflow"]["output"]
    assert workflow["cloud-engineer"]["refreshed"]["pool_sizes"] == [0, 0]
    assert workflow["data-analyst"]["refreshed"]["pool_sizes"] == [0, 0]
    assert all(role["fixed"]["shortlist_overlap"] == 5 for role in workflow.values())
    heldout = audit["heldout_gate"]["output"]
    ungated = audit["heldout_ungated"]["output"]
    assert set(heldout) == set(ungated) == {"2511", "586"}
    assert all(
        role["evaluated_cvs"] == 19 and not any(role["admitted"].values())
        for role in heldout.values()
    )
    assert all(role["scored_without_gate"] == 19 for role in ungated.values())
    assert (
        f"diagnostic completes all {sum(r['scored_without_gate'] for r in ungated.values())} Jev assessments"
        in TEX
    )
    assert (
        f"are {ungated['2511']['mean']:.3f} for Lead Network Engineer and "
        f"{ungated['586']['mean']:.3f} for Analytics Engineer" in TEX
    )
    excerpt = audit["excerpt_audit"]
    assert excerpt["archive"] == {
        "positive_labels": 1475,
        "present_excerpts": 602,
        "explicit_denial_flags": 0,
    }
    assert all(
        row["expected_excerpt_for_rule"] == row["negation_aware_excerpt"]
        for row in excerpt["probes"]
    )
    original = audit["workflow_original"]
    cloud, analyst = (original["output"][role] for role in roles)
    assert [len(labels) for labels in cloud["refreshed"]["rubric_labels"]] == [19, 20]
    assert cloud["refreshed"]["pool_sizes"] == [8, 8] and cloud["refreshed"]["pool_overlap"] == 8
    assert cloud["refreshed"]["shortlist_overlap"] == 5 and cloud[
        "fixed_vs_refreshed_top_five_overlap"
    ] == [5, 5]
    assert [len(labels) for labels in analyst["refreshed"]["rubric_labels"]] == [14, 14]
    assert (
        analyst["refreshed"]["pool_sizes"] == [15, 15]
        and analyst["refreshed"]["pool_overlap"] == 15
    )
    assert analyst["refreshed"]["shortlist_overlap"] == 4 and analyst[
        "fixed_vs_refreshed_top_five_overlap"
    ] == [5, 4]
    assert original["journal"]["attempts_by_status"] == [
        {"model": "deepseek-flash", "status": "ok", "count": 4},
        {"model": "jev-1.14.0", "status": "ok", "count": 154},
    ]
    print(
        "PASS: live DeepSeek baselines, matched references, refreshed workflows, and held-out analyses match aggregate outputs."
    )


def check_shortlist_boundary():
    """Check the experiment about candidates near fifth place."""
    audit = json.loads(
        (ROOT / "results/reviewer_protocol/shortlist_boundary_summary.json").read_text(
            encoding="utf-8"
        )
    )
    archived = audit["archive"]
    for label, key in (
        ("Probability only", "probability"),
        ("Margin or variance, cap 1", "margin_1"),
        ("Margin or variance, cap 3", "margin_3"),
        ("Random, cap 3", "random_3"),
        ("Tournament, one run", "tournament_run1"),
        ("Tournament, pooled", "tournament_pooled"),
    ):
        ndcg, precision, calls = values("tab_boundary_replay", label)
        row = archived["macro"][key]
        assert [ndcg, precision, calls] == [
            round(row["ndcg@5"], 3),
            round(row["p@5"], 3),
            row["pair_calls"],
        ], label
    margin = archived["macro"]["margin_3"]
    tournament = archived["macro"]["tournament_run1"]
    assert f"{margin['pair_calls']} of the {tournament['pair_calls']} pairwise responses" in TEX
    for key, other in (
        ("variance_3_minus_tournament_run1", tournament),
        ("variance_3_minus_probability", archived["macro"]["probability"]),
    ):
        delta = margin["ndcg@5"] - other["ndcg@5"]
        lower, upper = archived["conditional_cv_bootstrap_95"][key]
        assert f"{delta:.3f}" in TEX and rf"$[{lower:.3f},\,{upper:.3f}]$" in TEX
    fresh, heldout = (audit[mode] for mode in ("fresh", "heldout"))
    assert all(
        r["pairs_by_policy"]["margin"] == r["pairs_by_policy"]["variance"]
        for r in archived["roles"].values()
    )
    observations = [row for rows in fresh["roles_by_repeat"] for row in rows.values()]
    same_sets = sum(
        {tuple(pair) for pair in row["pairs_by_policy"]["margin"]}
        == {tuple(pair) for pair in row["pairs_by_policy"]["variance"]}
        for row in observations
    )
    assert f"{same_sets} of {len(observations)} role--repeat combinations" in TEX
    assert all(row["methods"]["margin_3"] == row["methods"]["variance_3"] for row in observations)
    fresh_calls = fresh["journal"]["attempts_by_status"]
    assert f"{fresh_calls[0]['count']} successful Jev pair requests" in TEX
    for mode in (fresh, heldout):
        for rows in mode["roles_by_repeat"]:
            for row in rows.values():
                assert all(len(pairs) <= 3 for pairs in row["pairs_by_policy"].values())
    assert heldout["plan"]["role_sizes"] == {"2511": 19, "586": 19}
    profiles = heldout["request_profiles"]
    assert f"{profiles['deepseek']['successful_requests']} successful DeepSeek requests" in TEX
    assert f"{profiles['jev']['successful_requests']} successful Jev requests" in TEX
    for role, method, target in (
        ("2511", "probability", [1.0, 1.0]),
        ("586", "probability", [0.345, 0.360]),
        ("586", "variance_3", [0.345, 0.491]),
        ("586", "deepseek_expected", [0.699, 0.699]),
        ("586", "deepseek_listwise", [0.553, 0.553]),
    ):
        assert [
            round(rows[role]["methods"][method]["ndcg@5"], 3) for rows in heldout["roles_by_repeat"]
        ] == target
        assert all(f"{value:.3f}" in TEX for value in target)
    assert [
        heldout["reference_detail"][role]["positive_reference_scores"] for role in ("2511", "586")
    ] == [1, 5]
    print("PASS: shortlist boundary replay and live request budgets match the saved experiment.")


def check_full_model_comparison():
    """Check the full comparison between Jev and DeepSeek."""
    folder = ROOT / "results/reviewer_protocol"
    result = json.loads((folder / "full_model_comparison.json").read_text(encoding="utf-8"))
    counts = result["overall_counts"]
    assert f"{counts['matched']:,} of {counts['judgments']:,} criterion labels" in TEX
    assert rf"{100 * counts['matched'] / counts['judgments']:.2f}\%" in TEX
    assert (
        f"Jev retains {counts['jev_repeat_matches']:,} of {counts['repeat_judgments']:,} labels"
        in TEX
    )
    assert f"DeepSeek retains {counts['deepseek_repeat_matches']:,}" in TEX
    expected = (
        ("Jev vs. DeepSeek", result["cross_model_ranks"]),
        ("Jev vs. archived reference", result["ranks_vs_archive"]["jev"]),
        ("DeepSeek vs. archived reference", result["ranks_vs_archive"]["deepseek"]),
    )
    for label, rows in expected:
        assert values("tab_full_model_ranks", label) == [
            round(row[metric], 3) for row in rows for metric in ("spearman", "kendall_tau")
        ]
    for cutoff, row in result["gate"]["thresholds"].items():
        shown = f"{float(cutoff):.2f}"
        assert values("tab_gate_model_agreement", shown) == [
            row["observations"],
            round(100 * row["matched"] / row["judgments"], 2),
            round(row["spearman"], 3),
            round(row["kendall_tau"], 3),
        ]
    assert (
        all(r["observations"] > 0 for r in result["roles"].values()) and len(result["roles"]) == 10
    )
    assert (
        sum(r["listwise_calls"] for r in result["roles"].values())
        + 2 * sum(r["observations"] for r in result["roles"].values())
        == 558
    )
    probes = json.loads((folder / "evidence_model_probes.json").read_text(encoding="utf-8"))
    assert f"{len(probes['cases'])} controlled synthetic cases" in TEX
    assert all(count == len(probes["cases"]) for count in probes["counts"].values())
    assert (folder / "model_comparison_replay.json.gz").is_file()
    print(
        "PASS: full-scale model comparison, probability repeats, threshold results, and evidence probes match their artifacts."
    )


def check_figure_files():
    """Check the size, format, and source data of the figures."""
    folder = ROOT / "docs" / "figures"
    manifest = json.loads((folder / "figure_manifest.json").read_text(encoding="utf-8"))
    source = ROOT / manifest["source_results"]
    for name, expected in manifest["source_sha256"].items():
        actual = hashlib.sha256((source / name).read_bytes()).hexdigest()
        assert actual == expected, ("figure source changed", name)
    assert manifest["format"] == "png"
    assert not list(folder.glob("*.pdf")), "PDF figures remain"
    for figure in manifest["figures"]:
        name = figure["name"]
        with Image.open(folder / f"{name}.png") as chart:
            dpi = figure["png_dpi"]
            expected_size = tuple(
                round(figure[key] * dpi) for key in ("width_inches", "height_inches")
            )
            assert chart.format == "PNG" and chart.size == expected_size, name
            assert all(abs(actual - dpi) < 1 for actual in chart.info["dpi"]), name
            chart.verify()

    images = re.findall(r"\\includegraphics\[([^]]*)\]\{([^}]+)\}", TEX)
    assert images, "no manuscript figures"
    for options, filename in images:
        width = re.fullmatch(r"width=(\d+(?:\.\d+)?|\.\d+)?\\(columnwidth|textwidth)", options)
        assert width and 0 < float(width[1] or "1") <= 1 and filename.endswith(".png"), filename
        assert width[2] == (
            "textwidth" if filename == "repeatability_metrics.png" else "columnwidth"
        )
        with Image.open(folder / filename) as image:
            assert image.format == "PNG", filename
            assert all(abs(dpi - 600) < 1 for dpi in image.info["dpi"]), filename
            image.verify()
    print("PASS: manuscript result charts use 600 dpi PNGs.")


def check_latex(tex):
    """Check that braces, labels, and citations in the LaTeX text are complete."""
    balance = 0
    position = 0
    while position < len(tex):
        if tex[position] == "\\":
            position += 2
            continue
        if tex[position] == "{":
            balance += 1
        elif tex[position] == "}":
            balance -= 1
            assert balance >= 0, ("unmatched brace", position)
        position += 1
    assert balance == 0, "unbalanced braces"
    stack = []
    for kind, env in re.findall(r"\\(begin|end)\{([^}]+)\}", tex):
        if kind == "begin":
            stack.append(env)
        else:
            assert stack and stack.pop() == env, ("environment", env)
    assert not stack
    labels = re.findall(r"\\label\{([^}]+)\}", tex)
    assert len(labels) == len(set(labels)), "duplicate labels"
    refs = set(re.findall(r"\\(?:ref|eqref|pageref)\{([^}]+)\}", tex))
    assert refs <= set(labels), ("missing references", refs - set(labels))
    bib = set(re.findall(r"\\bibitem\{([^}]+)\}", tex))
    cites = {c.strip() for group in re.findall(r"\\cite\{([^}]+)\}", tex) for c in group.split(",")}
    assert cites == bib, ("missing or unused citations", cites - bib, bib - cites)


def check_assessment_efficiency():
    """Check the time and cost numbers in the paper."""
    from collections import Counter

    report = json.loads(
        (ROOT / "results/reviewer_protocol/assessment_cost_benchmark.json").read_text(
            encoding="utf-8"
        )
    )
    records = report["observations"]
    counts = Counter(row["role"] for row in records)
    assert len(records) == 30 and len(counts) == 10 and set(counts.values()) == {3}
    assert len({row["cv_key"] for row in records}) == 26
    assert all(
        row["order"] == (["jev", "deepseek"] if index % 2 == 0 else ["deepseek", "jev"])
        for index, row in enumerate(records)
    )
    costs = {"peak": [], "off_peak": []}
    medians, p90s = [], []
    for provider in ("jev", "deepseek"):
        assert all(
            len(row[provider]) == 1 and row[provider][0]["status"] == "ok" for row in records
        )
        attempts = [row[provider][0] for row in records]
        elapsed = [attempt["elapsed_ms"] for attempt in attempts]
        medians.append(round(statistics.median(elapsed)))
        p90s.append(round(statistics.quantiles(elapsed, n=10, method="inclusive")[-1]))
        usage = Counter()
        for attempt in attempts:
            usage.update(attempt["tokens"])
        assert usage == report["providers"][provider]["tokens"]
        card = report["rate_card"]
        for band in costs:
            rates = (
                {key: card["jev"][key] for key in ("input", "output")}
                if provider == "jev"
                else card[provider][band]
            )
            charge = sum(usage[key] * rate for key, rate in rates.items()) / card["tokens_per_unit"]
            costs[band].append(round(1000 * charge / len(records), 4))
        if provider == "deepseek":
            assert usage["cache_hit"] + usage["cache_miss"] == usage["input"]
            assert rf"{100 * usage['cache_hit'] / usage['input']:.1f}\%" in TEX

    assert f"{medians[0]} & {medians[1]}" in MAIN_TEX
    for value in (*medians, *p90s):
        assert f"{value:,}~ms" in TEX, value
    for band in costs.values():
        assert " & ".join(f"{value:.2f}" for value in band) in MAIN_TEX, band
        assert all(f"{value:.4f}" in TEX for value in band), band
    print("PASS: matched assessment latency and token-rate cost table match saved request records.")


def check_main_paper(decisions, agreement_count):
    """Compare the numbers printed in docs/main.tex with the saved results."""
    live = json.loads(
        (ROOT / "results/reviewer_protocol/full_model_comparison.json").read_text(encoding="utf-8")
    )
    coverage = json.loads(
        (ROOT / "results/reviewer_protocol/reviewer_coverage_audit.json").read_text(
            encoding="utf-8"
        )
    )
    counts = live["overall_counts"]
    label_names = ("none", "partial", "strong")
    initial_table = [
        [
            sum(row["llm_label"] == deepseek and row["jev_label"] == jev for row in decisions)
            for jev in label_names
        ]
        for deepseek in label_names
    ]
    # The saved live table has Jev labels in rows. The paper has DeepSeek labels in rows.
    live_table = [list(row) for row in zip(*live["confusion_jev_rows_deepseek_columns"])]

    paper_numbers = [
        rf"\textbf{{{100 * agreement_count / len(decisions):.1f}\%}}",
        rf"\textbf{{{100 * counts['matched'] / counts['judgments']:.1f}\%}}",
        f"{len(decisions):,} decisions",
        f"{counts['judgments']:,} decisions",
    ]
    supplement_numbers = []
    for index, label in enumerate(label_names):
        shares = [
            rf"{100 * table_counts[index][index] / sum(table_counts[index]):.1f}\%"
            for table_counts in (initial_table, live_table)
        ]
        paper_numbers.append(" & ".join([label.capitalize(), *shares]))
        supplement_numbers.append(f"{live_table[index][index]:,} of {sum(live_table[index]):,}")
    # The most common disagreement: DeepSeek says partial, Jev says none.
    for table_counts in (initial_table, live_table):
        disagreements = sum(map(sum, table_counts)) - sum(
            table_counts[index][index] for index in range(3)
        )
        supplement_numbers.append(f"{table_counts[1][0]:,} of {disagreements:,}")
        assert table_counts[1][0] > disagreements / 2

    low, high = live["ci_95_cv_bootstrap"]["model_label_agreement"]
    paper_numbers.append(rf"95\% CI {100 * low:.1f}--{100 * high:.1f}\%")
    repeated = [
        100 * counts[f"{model}_repeat_matches"] / counts["repeat_judgments"]
        for model in ("jev", "deepseek")
    ]
    paper_numbers.append(rf"{repeated[0]:.1f}\% & {repeated[1]:.1f}\%")
    supplement_numbers += [rf"{repeated[0]:.2f}\%", rf"{repeated[1]:.2f}\%"]
    low, high = live["ci_95_cv_bootstrap"]["jev_minus_deepseek_repeat_agreement"]
    gap = repeated[0] - repeated[1]
    paper_numbers.append(
        rf"{gap:.1f} percentage points (95\% CI {100 * low:.1f}--{100 * high:.1f})"
    )
    supplement_numbers.append(
        rf"{gap:.2f} percentage points (95\% interval [{100 * low:.2f}, {100 * high:.2f}])"
    )

    repeat_ranks = live["repeat_ranks"]
    paper_numbers.append(
        f"{repeat_ranks['jev']['spearman']:.3f} & {repeat_ranks['deepseek']['spearman']:.3f}"
    )
    for model in ("jev", "deepseek"):
        supplement_numbers.append(
            f"{repeat_ranks[model]['spearman']:.3f} and {repeat_ranks[model]['kendall_tau']:.3f}"
        )
    supplement_numbers.append(f"{repeat_ranks['jev_quarters']['spearman']:.3f}")
    assert repeat_ranks["jev_quarters"]["spearman"] > repeat_ranks["deepseek"]["spearman"]
    assert {f"{row['spearman']:.2f}" for row in live["cross_model_ranks"]} == {"0.77"}
    brier = [
        counts[f"{model}_ref_brier_total"] / counts["judgments"] for model in ("jev", "deepseek")
    ]
    paper_numbers.append(f"{brier[0]:.2f} & {brier[1]:.2f}")
    for model, exponent in (("jev", 5), ("deepseek", 3)):
        variance = counts[f"{model}_repeat_strength_variance_total"] / counts["repeat_judgments"]
        supplement_numbers.append(rf"{variance * 10**exponent:.2f}\times10^{{-{exponent}}}")

    method_scores = {
        row["method"]: float(row["mean"])
        for row in read_rows("ranking_agreement.csv")
        if row["metric"] == "spearman"
    }
    paper_numbers += [
        rf"Uses all label probabilities & \textbf{{{method_scores['jev_prob']:.2f}}}",
        f"Uses the most probable label & {method_scores['jev_hard']:.2f}",
        f"Orders small groups of CVs & {live['listwise_vs_archive']['spearman']:.2f}",
    ]
    retained = coverage["gate"]["mean_model_reference_retention"]
    for (cutoff, row), name in zip(
        live["gate"]["thresholds"].items(), ("loosest", "primary", "strictest")
    ):
        paper_numbers.append(
            rf"{float(cutoff):.2f} ({name}) & {row['observations']} & {row['spearman']:.2f} & {100 * retained[cutoff]:.0f}\%"
        )
    excerpt = coverage["excerpt"]
    paper_numbers.append(f"{excerpt['supports_assigned_strength']} of {excerpt['excerpt_present']}")
    for text in paper_numbers:
        assert text in MAIN_TEX, ("number missing from main.tex", text)
    for text in supplement_numbers:
        assert text in TEX, ("number missing from the supplement", text)

    for tex in (MAIN_TEX, TEX):
        first_citations = list(
            dict.fromkeys(
                key.strip()
                for group in re.findall(r"\\cite\{([^}]+)\}", tex)
                for key in group.split(",")
            )
        )
        assert first_citations == re.findall(r"\\bibitem\{([^}]+)\}", tex)
    for label in re.findall(r"\\label\{((?:tab|fig):[^}]+)\}", MAIN_TEX):
        assert rf"\ref{{{label}}}" in MAIN_TEX, ("table or figure is never mentioned", label)
    print("PASS: main paper numbers, citation order, and table and figure references.")


def check_shortlist_review_replay():
    from evaluate_shortlist_review import REPLAY, evaluate

    with gzip.open(REPLAY, "rt", encoding="utf-8") as handle:
        report = evaluate(json.load(handle))
    saved = json.loads(REPLAY.with_name("shortlist_review_replay.json").read_text(encoding="utf-8"))
    assert json.loads(json.dumps(report)) == saved
    assert f"{report['linear_weighted_kappa']:.3f}" in TEX
    print("PASS: shortlist review and ordinal agreement match the replay.")


def check_additional_reviewer_evidence():
    from run_full_workflow_repeats import compare_runs

    folder = ROOT / "results/reviewer_protocol"
    workflow = json.loads((folder / "full_workflow_repeats.json").read_text(encoding="utf-8"))
    roles = workflow["roles"]
    assert len(roles) == 10 and {len(row["replay"]["refreshed"]) for row in roles.values()} == {2}
    for role in roles.values():
        for condition in ("fixed", "refreshed"):
            records = role["replay"][condition]
            saved = role[condition]
            assert [len(run["base"]) for run in records] == saved["pool_sizes"]
            assert saved["pair_calls"] == sum(run["pair_calls"] for run in records)
            for key, expected in compare_runs(*records).items():
                assert expected == saved[key], (key, condition)
    for condition in ("fixed", "refreshed"):
        actual = sum(
            row[condition]["top_five_overlap_final"] < min(5, max(row[condition]["pool_sizes"]))
            for row in roles.values()
        )
        assert actual == workflow["summary"][condition]["roles_with_changed_top_five"]
    assert "changes top-five membership in 2 of 10 roles" in TEX
    assert "changes top-five membership in 6 of 10 roles" in TEX

    fit = json.loads((folder / "matched_fit_comparison.json").read_text(encoding="utf-8"))
    assert fit["unique_pairs"] == 40
    for arm in ("overall", "technical"):
        served = [x for x in fit["observations"] if x["arm"] == arm]
        assert len(served) == fit["arms"][arm]["n_jev"] == 160
        assert (
            len({(x["role"], tuple(x["pair"]), x["order"]) for x in served})
            == fit["arms"][arm]["n_deepseek"]
            == 80
        )
        assert (
            sum(x["jev_label"] == x["deepseek_label"] for x in served) == fit["arms"][arm]["match"]
        )
    for label, row in (
        ("Tied", "tied"),
        ("Positive, at most 0.05", "close"),
        ("Above 0.05", "separated"),
    ):
        overall, technical = (
            fit["arms"][arm]["by_archived_gap"][row] for arm in ("overall", "technical")
        )
        assert values("tab_fit_difficulty", label) == [
            overall["decisions"],
            overall["match"],
            technical["match"],
        ]

    audit = json.loads((folder / "reviewer_coverage_audit.json").read_text(encoding="utf-8"))
    excerpt = audit["excerpt"]
    present = [row for row in excerpt["records"] if row["excerpt_present"]]
    assert len(excerpt["records"]) == excerpt["sample"] == 117
    assert len(present) == excerpt["excerpt_present"] == 59
    assert (
        sum(row["supports_assigned_strength"] for row in present)
        == excerpt["supports_assigned_strength"]
        == 28
    )
    assert "28 of 59 excerpts" in TEX
    for files in audit["frozen_input_manifest"].values():
        for item in files:
            assert hashlib.sha256((ROOT / item["path"]).read_bytes()).hexdigest() == item["sha256"]
    for threshold, retention in audit["gate"]["mean_model_reference_retention"].items():
        expected = statistics.mean(
            row[threshold]["reference_top_five_fraction"] for row in audit["gate"]["roles"].values()
        )
        assert math.isclose(retention, expected)
    print(
        "PASS: all-role workflow replay, matched fit outcomes, excerpt audit, and frozen input hashes."
    )


def main(pdf=None):
    check_latex(MAIN_TEX)
    check_latex(TEX)
    names = dict(
        zip(
            (
                "ai-automation-specialist",
                "analytics-engineer",
                "cloud-engineer",
                "data-analyst",
                "data-engineer",
                "data-scientist",
                "devops-engineer",
                "full-stack-ai-engineer",
                "ml-engineer",
                "systems-infrastructure-engineer",
            ),
            (
                "AI Automation Specialist",
                "Analytics Engineer",
                "Cloud Engineer",
                "Data Analyst",
                "Data Engineer",
                "Data Scientist",
                "DevOps Engineer",
                "Full Stack AI Engineer",
                "ML Engineer",
                "Systems/Infrastructure Engineer",
            ),
        )
    )
    summary = read_rows("summary.csv")
    decisions = read_rows("criterion_agreement.csv")
    agreement_count = sum(int(decision["agree"]) for decision in decisions)
    assert len(summary) == 10 and sum(int(s["n_candidates"]) for s in summary) == 231
    assert len(decisions) == 5157 and agreement_count == 4468
    assert len(list((ROOT / "cv").glob("*.pdf"))) == 100
    for item in summary:
        job = item["job"]
        expected = [
            display(item[k])
            for k in ("jev_hard_spearman", "jev_prob_spearman", "jev_final_spearman")
        ]
        assert values("tab_role_agreement", names[job]) == expected, job

    ranking = {(r["method"], r["metric"]): r for r in read_rows("ranking_agreement.csv")}

    source_metrics = {}
    for job in names:
        path = ROOT / "runs" / "run-t067-r3" / job / "ranking.json"
        source_metrics[job] = json.loads(path.read_text(encoding="utf-8"))["metrics"]
    repeats = reliability(source_metrics)
    for job, _, consistency, tau in repeats:
        expected = [display(tau), display(100 * float(consistency))]
        assert values("tab_reliability", names[job]) == expected, job
    mean_tau = statistics.mean(float(r[3]) for r in repeats)
    mean_consistency = statistics.mean(m["repeat_consistency"] for m in source_metrics.values())
    assert values("tab_reliability", r"\textbf{Mean}") == [
        display(mean_tau),
        display(100 * mean_consistency),
    ]
    assert rf"Kendall's $\tau$ of {mean_tau:.2f}" in TEX
    assert rf"mean selection agreement of {100 * mean_consistency:.2f}\%" in TEX
    for label in ("strong", "partial", "none"):
        label_decisions = [decision for decision in decisions if decision["llm_label"] == label]
        correct = sum(int(decision["agree"]) for decision in label_decisions)
        confusion = [
            sum(decision["jev_label"] == pred for decision in label_decisions)
            for pred in ("none", "partial", "strong")
        ]
        expected = [*confusion, len(label_decisions), display(100 * correct / len(label_decisions))]
        assert values("tab_criterion_accuracy", rf"\emph{{{label}}}") == expected, label
    accuracy = 100 * agreement_count / len(decisions)
    totals = [
        sum(decision["jev_label"] == pred for decision in decisions)
        for pred in ("none", "partial", "strong")
    ]
    assert values("tab_criterion_accuracy", r"\textbf{Overall}") == [
        *totals,
        len(decisions),
        display(accuracy),
    ]
    assert rf"matching {agreement_count:,} of {len(decisions):,} criterion decisions" in TEX
    for old in (
        "initial three-role",
        "sec_topfive_accuracy",
        "tab_topfive_accuracy",
        "0.9088",
        "0.6886",
        "181 pairs",
        "250 decisions",
    ):
        assert old not in TEX.lower(), old
    check_manuscript_sections()
    check_reported_metrics(ranking)
    check_reported_variance(source_metrics)
    check_review_results(names)
    check_gate_sweep(names)
    check_controlled_pairs()
    check_fresh_assessment()
    check_deepseek_review()
    check_shortlist_boundary()
    check_full_model_comparison()
    check_figure_files()
    check_main_paper(decisions, agreement_count)
    check_shortlist_review_replay()
    check_assessment_efficiency()
    check_additional_reviewer_evidence()
    print(
        "PASS: LaTeX braces, environments, references, and citations in the paper and supplement."
    )
    if pdf:
        from pypdf import PdfReader

        count = len(PdfReader(pdf).pages)
        limit = 6
        assert 0 < count <= limit, f"Main paper compiles to {count} pages (limit: {limit})."
        print(f"PASS: main paper compiles to {count} pages including references.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Verify manuscript results and optionally check the compiled page count."
    )
    parser.add_argument("--pdf", type=Path, help="Compiled main-paper PDF, including references.")
    main(parser.parse_args().pdf)
