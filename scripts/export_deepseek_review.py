"""Publish de-identified aggregates for the live DeepSeek follow-up."""

from common import ROOT
from review_protocol import read, write


def main():
    """Collect the experiment summaries into one file."""
    runs = ROOT / "results/reviewer_runs"
    protocol = ROOT / "results/reviewer_protocol"
    inputs = {
        "comparators": "deepseek_compare",
        "direct_listwise": "deepseek_listwise",
        "workflow": "deepseek_refresh_indexed",
        "workflow_original": "deepseek_refresh_original",
        "heldout_gate": "deepseek_heldout",
        "heldout_ungated": "deepseek_heldout_probe",
    }
    results = {name: read(runs / folder / "summary.json") for name, folder in inputs.items()}
    results["matched_reference"] = read(protocol / "controlled_pair_summary.json")[
        "direct_reference"
    ]
    results["excerpt_audit"] = read(protocol / "excerpt_audit.json")
    assert set(results["heldout_gate"]["output"]) == set(results["heldout_ungated"]["output"])
    for key in inputs:
        plan = results[key]["plan"]
        assert plan["provider"] == "deepseek" and plan["model"] == "deepseek-flash"
    write(protocol / "deepseek_review_summary.json", results)


if __name__ == "__main__":
    main()
