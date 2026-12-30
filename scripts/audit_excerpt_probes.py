"""Count explicit negation in the archived excerpts and replay controlled text probes."""

from collections import Counter

from common import ROOT
from assessment import denies_experience, find_evidence, mentions
from models import Candidate
from review_protocol import read, write


PROBES = (
    ("explicit-positive", "I built automated Python pipelines.", True),
    ("negation-no-experience", "I have no experience with Python.", False),
    ("negation-never-used", "I have never used Python in a project.", False),
    ("negation-resume-field", "Python: none", False),
    ("unrelated-negation", "I never used Java, but I used Python.", True),
    ("not-only", "I maintained not only Python services but also Java services.", True),
    ("weak-literal", "Skills: Python.", True),
    ("unnamed-paraphrase", "I wrote automated scripts in a general-purpose language.", False),
)


def main():
    """Count the saved excerpts and test the short example sentences."""
    counts = Counter()
    for path in sorted((ROOT / "runs/run-t067-r3").glob("*/assessments.json")):
        for candidate in read(path).values():
            for decision in candidate["evaluations"]:
                if decision["evidence_strength"] == "none":
                    continue
                counts["positive_labels"] += 1
                text = decision["evidence"]
                if text:
                    counts["present_excerpts"] += 1
                    counts["explicit_denial_flags"] += denies_experience(
                        text, decision["requirement"]
                    )
    probes = [
        {
            "case": name,
            "expected_excerpt_for_rule": expected,
            "literal_match": mentions(text, "Python"),
            "negation_aware_excerpt": find_evidence(Candidate(id="probe", raw_text=text), "Python")
            is not None,
        }
        for name, text, expected in PROBES
    ]
    if not all(row["expected_excerpt_for_rule"] == row["negation_aware_excerpt"] for row in probes):
        raise ValueError("Excerpt-probe regression.")
    write(
        ROOT / "results/reviewer_protocol/excerpt_audit.json",
        {"archive": dict(counts), "probes": probes},
    )


if __name__ == "__main__":
    main()
