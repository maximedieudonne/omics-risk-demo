# scripts/step4_pca_preview.py
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("step4")


def main() -> None:
    counts = pd.read_csv("data/processed/counts_aligned.tsv", sep="\t", index_col=0)
    surv = pd.read_csv("data/processed/survival_metadata.tsv", sep="\t")

    # Ensure same sample order
    counts = counts[surv["sample_id"]]

    # Filter low-expression genes
    keep = (counts > 10).sum(axis=1) >= (0.2 * counts.shape[1])
    counts = counts.loc[keep]

    logger.info("Counts after filtering: %d genes", counts.shape[0])

    # Log transform
    X = np.log2(counts + 1)

    # PCA expects samples x features
    X = X.T

    X_scaled = StandardScaler().fit_transform(X)

    pca = PCA(n_components=2)
    pcs = pca.fit_transform(X_scaled)

    pca_df = pd.DataFrame(
        pcs,
        columns=["PC1", "PC2"],
    )
    pca_df["os_status"] = surv["os_status"].values

    plt.figure()
    for status, label in [(0, "Alive"), (1, "Dead")]:
        subset = pca_df[pca_df["os_status"] == status]
        plt.scatter(subset["PC1"], subset["PC2"], label=label)

    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    plt.legend()
    plt.title("PCA of tumor expression (colored by survival status)")
    plt.tight_layout()

    out = Path("reports/figures")
    out.mkdir(parents=True, exist_ok=True)
    plt.savefig(out / "pca_survival_preview.png", dpi=150)

    logger.info("PCA plot saved.")


if __name__ == "__main__":
    main()
