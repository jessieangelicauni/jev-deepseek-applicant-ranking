"""Draw the ranking pipeline diagram used in the paper supplement."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
INK = "#202020"


def diagram(height):
    """Make an empty drawing area."""
    figure = plt.figure(figsize=(3.5, height), facecolor="white")
    axis = figure.add_axes([0, 0, 1, 1], xlim=(0, 3.5), ylim=(0, height))
    axis.set_axis_off()
    return figure, axis


def box(
    axis,
    bottom,
    title,
    *,
    left=0.16,
    width=3.18,
    height=0.45,
    is_bold=False,
    fill_color="white",
    font_size=8.4,
):
    """Draw one box with a title."""
    axis.add_patch(
        FancyBboxPatch(
            (left, bottom),
            width,
            height,
            boxstyle="round,pad=0.012,rounding_size=0.035",
            edgecolor=INK,
            facecolor=fill_color,
            linewidth=2.0 if is_bold else 0.95,
        )
    )
    axis.text(
        left + width / 2,
        bottom + height / 2,
        title,
        ha="center",
        va="center",
        fontsize=font_size,
        fontweight="bold",
        color=INK,
        linespacing=1.15,
    )


def arrow(axis, start, end):
    """Draw an arrow between two points."""
    axis.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="->",
            mutation_scale=11,
            linewidth=1.05,
            color=INK,
            shrinkA=0,
            shrinkB=1.5,
        )
    )


def draw_pipeline():
    """Draw all steps from the inputs to the final ranking."""
    figure, axis = diagram(6.10)
    stages = (
        (5.51, "INPUTS", False, "#F4F4F4"),
        (4.87, "STAGE 0: RUBRIC EXTRACTION", False, "white"),
        (4.23, "SHORTLIST GATE", False, "white"),
        (3.59, "STAGE 1: JEV ASSESSMENT", True, "white"),
        (2.95, "EVIDENCE GROUNDING", False, "white"),
        (2.31, "CRITERION SCORING", True, "white"),
        (1.67, r"ROUTING · $\delta=0.05$", True, "white"),
    )
    for bottom, title, is_bold, fill_color in stages:
        box(axis, bottom, title, is_bold=is_bold, fill_color=fill_color)
    for upper, lower in zip(stages, stages[1:]):
        arrow(axis, (1.75, upper[0] - 0.01), (1.75, lower[0] + 0.47))

    axis.plot([1.75, 1.75], [1.65, 1.35], color=INK, linewidth=1.05)
    axis.plot([0.92, 2.58], [1.35, 1.35], color=INK, linewidth=1.05)
    arrow(axis, (0.92, 1.35), (0.92, 1.12))
    arrow(axis, (2.58, 1.35), (2.58, 1.12))
    axis.text(0.84, 1.43, "multi-applicant cluster", ha="center", fontsize=6.5, color=INK)
    axis.text(2.62, 1.43, "singleton cluster", ha="center", fontsize=6.5, color=INK)
    box(
        axis,
        0.57,
        "STAGE 2:\nPAIRWISE TOURNAMENT",
        left=0.16,
        width=1.52,
        height=0.53,
        is_bold=True,
        font_size=7.3,
    )
    box(axis, 0.57, "DIRECT RANK", left=1.84, width=1.50, height=0.53, font_size=8)
    axis.plot([0.92, 0.92, 2.59, 2.59], [0.55, 0.43, 0.43, 0.55], color=INK, linewidth=1.05)
    arrow(axis, (1.75, 0.43), (1.75, 0.28))
    axis.text(
        1.75,
        0.15,
        "FINAL RANKING",
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color=INK,
    )
    return figure


def main():
    """Draw the diagram and save it as a PNG."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans"}):
        figure = draw_pipeline()
        figure.savefig(OUTPUT / "pipeline_architecture.png", dpi=600)
        plt.close(figure)


if __name__ == "__main__":
    main()
