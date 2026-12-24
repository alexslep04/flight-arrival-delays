"""Figures from small saved summary tables only; no Spark session required."""



import csv

import json

from pathlib import Path





def draw(root):

    import matplotlib



    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    import numpy as np



    root = Path(root)

    dest = root / "figures"

    dest.mkdir(exist_ok=True)



    def read(name):

        with (root / "tables" / name).open() as handle:

            return list(csv.DictReader(handle))



    for kind in ["covariance", "correlation"]:

        rows = read("numeric_" + kind + ".csv")

        labels = [row["feature"] for row in rows]

        matrix = np.array([[float(row[k]) for k in labels] for row in rows])

        fig, ax = plt.subplots(figsize=(10, 8))

        kwargs = {"vmin": -1, "vmax": 1} if kind == "correlation" else {}

        pic = ax.imshow(matrix, cmap="coolwarm", **kwargs)

        ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=8)

        ax.set_yticks(range(len(labels)), labels, fontsize=8)

        ax.set(

            xlabel="Numerical predictor",

            ylabel="Numerical predictor",

            title="Training numerical " + kind + " after median imputation",

        )

        fig.colorbar(

            pic,

            ax=ax,

            label="Pearson r"

            if kind == "correlation"

            else "Covariance in original units",

        )

        fig.tight_layout()

        fig.savefig(dest / ("numeric_" + kind + ".png"), dpi=180)

        plt.close(fig)

    rows = read("pca_variance.csv")

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.plot(

        [int(r["component"]) for r in rows],

        [float(r["cumulative_variance"]) for r in rows],

        marker="o",

        label="Cumulative explained variance",

    )

    ax.axhline(0.95, linestyle="--", color="gray", label="95% reference")

    ax.set(

        xlabel="Number of principal components",

        ylabel="Explained variance fraction",

        title="PCA of standardized numerical training predictors",

        ylim=(0, 1.03),

    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(dest / "pca_variance.png", dpi=180)

    plt.close(fig)

    rows = read("rf_importance_grouped.csv")

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.barh(

        [r["feature"] for r in rows][::-1], [float(r["importance"]) for r in rows][::-1]

    )

    ax.set(

        xlabel="Summed MLlib impurity importance",

        ylabel="Predictor",

        title="Exploratory random forest importance on training flights",

    )

    fig.tight_layout()

    fig.savefig(dest / "rf_importance.png", dpi=180)

    plt.close(fig)

    rows = json.loads((root / "tables/classes_train.json").read_text())

    rows = sorted((r for r in rows if r["label"] is not None), key=lambda r: r["label"])

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.bar(

        [

            "Less than 15 min late" if r["label"] == 0 else "At least 15 min late"

            for r in rows

        ],

        [r["count"] for r in rows],

    )

    ax.set(

        xlabel="Arrival class",

        ylabel="Training flights",

        title="Eligible training class distribution",

    )

    fig.tight_layout()

    fig.savefig(dest / "class_balance.png", dpi=180)

    plt.close(fig)

    (dest / "captions.txt").write_text(

        "All figures use aggregates computed in Spark over the full eligible training split. "

        "No flight-level plotting sample is used. Numerical heatmaps use training-median-imputed "

        "values in original units; PCA standardizes the same varying numerical predictors. "

        "RF importance sums encoded components within each original categorical feature. "

        "Only small summary matrices/tables were collected for plotting.\n"

    )

    print("Figures saved to " + str(dest), flush=True)

