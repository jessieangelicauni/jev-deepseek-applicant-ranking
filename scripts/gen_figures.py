"""Draw the chart that shows how stable the repeated rankings are."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.stats import kendalltau
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).resolve().parent.parent
ROLE_LABELS = {
    "ai-automation-specialist": "AI Automation Specialist",
    "analytics-engineer": "Analytics Engineer",
    "cloud-engineer": "Cloud Engineer",
    "data-analyst": "Data Analyst",
    "data-engineer": "Data Engineer",
    "data-scientist": "Data Scientist",
    "devops-engineer": "DevOps Engineer",
    "full-stack-ai-engineer": "Full-Stack AI Engineer",
    "ml-engineer": "Machine Learning Engineer",
    "systems-infrastructure-engineer": "Systems/Infrastructure Eng.",
}


def set_style():
    """Use the same colors and text size in every chart."""
    plt.rcdefaults()
    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    sns.set_palette(default_colors)
    plt.rcParams["font.size"] = 6.5


def save_plot(figure, output_folder, name):
    """Save the chart as a PNG and return its size."""
    figure.savefig(output_folder / f"{name}.png", dpi=600)
    width, height = figure.get_size_inches()
    plt.close(figure)
    return {
        "name": name,
        "width_inches": float(width),
        "height_inches": float(height),
        "png_dpi": 600,
    }


def clean_axes(axis):
    """Remove the grid and the lines that are not needed."""
    axis.set_facecolor("white")
    axis.grid(False)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def repeatability_dots(results_folder, output_folder):
    """Draw one dot per role and repeat."""
    manifest = json.loads((results_folder / "evaluation_manifest.json").read_text(encoding="utf-8"))
    run_dir = ROOT / manifest["source_run"]
    roles = sorted(ROLE_LABELS)
    points = np.empty((len(roles), 3))
    for role_index, role in enumerate(roles):
        ranking_file = run_dir / role / "ranking.json"
        ranking_data = json.loads(ranking_file.read_text(encoding="utf-8"))
        rankings = ranking_data["metrics"]["per_repeat_rankings"]
        if len(rankings) != 3:
            raise ValueError(f"Expected three saved pairwise repeats for {role}")
        rank_positions = [
            {candidate: rank for rank, candidate in enumerate(ranking)} for ranking in rankings
        ]
        for repeat_index in range(3):
            repeat_taus = [
                float(
                    kendalltau(
                        [
                            rank_positions[repeat_index][candidate]
                            for candidate in rankings[repeat_index]
                        ],
                        [
                            rank_positions[other_index][candidate]
                            for candidate in rankings[repeat_index]
                        ],
                    ).statistic
                )
                for other_index in range(3)
                if other_index != repeat_index
            ]
            points[role_index, repeat_index] = np.mean(repeat_taus)
    figure, axis = plt.subplots(figsize=(3.5, 3.0))
    clean_axes(axis)
    positions = np.arange(len(roles))
    colors = ("#236192", "#B45415", "#16766B")
    for repeat_index, (marker, color) in enumerate(zip(("o", "s", "^"), colors)):
        axis.plot(
            points[:, repeat_index],
            positions + 0.22 * (repeat_index - 1),
            marker=marker,
            linestyle="none",
            markersize=2.8,
            color=color,
            label=f"Repeat {repeat_index + 1}",
        )
    axis.set_ylim(len(roles) - 0.5, -0.5)
    axis.set_yticks(positions, [ROLE_LABELS[role] for role in roles])
    axis.set_xlim(0.90, 1.008)
    axis.set_xticks(np.linspace(0.90, 1.00, 6))
    axis.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axis.set_xlabel("Mean Kendall's $\\tau$ with the other two repeats")
    axis.tick_params(axis="y", length=0, pad=5, labelsize=6.3)
    axis.grid(axis="x", color="#DCE3E8", linewidth=0.55)
    axis.set_axisbelow(True)
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        bbox_transform=figure.transFigure,
        ncol=3,
        fontsize=6,
        frameon=False,
    )
    figure.subplots_adjust(top=0.87, bottom=0.17, left=0.42, right=0.96)
    return save_plot(figure, output_folder, "repeatability_metrics")


def main():
    """Draw the chart and save a note about the data it uses."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "llm_comparison_t067")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    set_style()
    figures = [
        repeatability_dots(args.results, args.out),
    ]
    source_names = ("evaluation_manifest.json",)
    report = {
        "source_results": args.results.resolve().relative_to(ROOT).as_posix(),
        "source_sha256": {
            name: hashlib.sha256((args.results / name).read_bytes()).hexdigest()
            for name in source_names
        },
        "font_size_points": plt.rcParams["font.size"],
        "format": "png",
        "figures": figures,
    }
    (args.out / "figure_manifest.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
