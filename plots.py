import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplconfig")))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def save_plots(df, core_numeric, group_numeric, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    ax = df["age"].plot(kind="hist", bins=10, edgecolor="black", title="Age Distribution")
    ax.set_xlabel("Age")
    ax.figure.tight_layout()
    ax.figure.savefig(output_dir / "age_distribution.png")
    plt.close(ax.figure)

    ax = df["age_group"].value_counts().sort_index().plot(kind="bar", title="Age Groups")
    ax.set_xlabel("Age group")
    ax.set_ylabel("Students")
    ax.figure.tight_layout()
    ax.figure.savefig(output_dir / "age_groups.png")
    plt.close(ax.figure)

    ax = (
        df["predicted_job"]
        .value_counts()
        .head(12)
        .sort_values()
        .plot(kind="barh", title="Top Predicted Careers")
    )
    ax.set_xlabel("Students")
    ax.figure.tight_layout()
    ax.figure.savefig(output_dir / "top_predicted_careers.png")
    plt.close(ax.figure)

    ax = df[core_numeric[1:]].plot(kind="box", rot=35, title="Cognitive Ability Scores")
    ax.set_ylabel("Score")
    ax.figure.tight_layout()
    ax.figure.savefig(output_dir / "cognitive_score_boxplot.png")
    plt.close(ax.figure)

    corr = df[core_numeric + group_numeric].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr.index)), corr.index)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Numeric Feature Correlation")
    fig.tight_layout()
    fig.savefig(output_dir / "numeric_correlation_heatmap.png")
    plt.close(fig)

    interests = pd.concat([df["primary_interest"], df["secondary_interest"]])
    ax = interests.value_counts().head(12).sort_values().plot(
        kind="barh", title="Top Student Interests"
    )
    ax.set_xlabel("Mentions")
    ax.figure.tight_layout()
    ax.figure.savefig(output_dir / "top_student_interests.png")
    plt.close(ax.figure)
