# 03_make_low_high_and_pca.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from omics_risk.survival.config_survival import USE_LOG1P
from pathlib import Path

from scipy.stats import zscore




def load_data(expr_path, clin_path):
    """
    Retourne :
      X : DataFrame (rows = patients, columns = genes)
      clin : DataFrame (rows = patients)
    """

    # --- Charger expression ---
    expr = pd.read_csv(expr_path, sep="\t", index_col=0)
    # expr : rows = genes, columns = samples

    # --- Charger clinique ---
    clin = pd.read_csv(clin_path, sep="\t")

    required_cols = {"sample_id", "os_time", "os_status"}
    if not required_cols.issubset(clin.columns):
        raise ValueError(f"Le fichier clinique doit contenir {required_cols}")

    clin = clin.set_index("sample_id")

    # --- Charger flags QC ---
    qc_flags = pd.read_csv(
        "reports/qc/sample_qc_flags.tsv",
        sep="\t",
        index_col=0
    )

    qc_cols = [c for c in qc_flags.columns if c != "is_outlier"]
    qc_flags["n_warnings"] = qc_flags[qc_cols].sum(axis=1)

    # on filtre seulement les outliers sévères
    good_samples = qc_flags.index[qc_flags["n_warnings"] < 1]

    # --- Filtrer expression et clinique ---
    expr = expr[expr.columns.intersection(good_samples)]
    clin = clin.loc[clin.index.intersection(good_samples)]

    # --- Aligner ---
    common_samples = expr.columns.intersection(clin.index)
    if len(common_samples) == 0:
        raise ValueError("Aucun sample commun après filtrage QC.")

    expr = expr[common_samples]
    clin = clin.loc[common_samples]

    # --- Transposer ---
    X = expr.T.copy()
    # rows = patients, columns = genes

    # --- Types ---
    clin["os_time"] = pd.to_numeric(clin["os_time"])
    clin["os_status"] = pd.to_numeric(clin["os_status"]).astype(int)

    print(f"[INFO] Samples conservés après QC : {X.shape[0]}")

    return X, clin


def log_transform(X: pd.DataFrame) -> pd.DataFrame:
    return np.log2(X + 1.0)


def main():
    expr_path = Path("/mnt/d/Callisto/repo/omics-risk-demo/data/processed/counts_aligned.tsv")
    clin_path = Path("/mnt/d/Callisto/repo/omics-risk-demo/data/processed/survival_metadata.tsv")

    X, clin = load_data(expr_path, clin_path)

    if USE_LOG1P:
        X = log_transform(X)

    results_dir = Path("reports/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    # --- Charger scores out-of-fold ---
    oof = pd.read_csv(results_dir / "oof_risk_scores.csv", index_col=0)
    df = clin.join(oof, how="inner")

    # --- Low / High par médiane ---
    med = df["risk_score"].median()
    df["risk_group"] = np.where(df["risk_score"] >= med, "high", "low")
    df.to_csv(results_dir / "patients_with_oof_scores_and_group.csv")

    # --- PCA (visualisation uniquement) ---
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.loc[df.index].values)

    pca = PCA(n_components=2)
    Z = pca.fit_transform(Xs)

    pca_df = pd.DataFrame(
        Z,
        index=df.index,
        columns=["PC1", "PC2"]
    ).join(df[["risk_score", "risk_group"]])

    pca_df.to_csv(results_dir / "pca_with_risk.csv")

    # ------------------------
    # Détection des outliers
    # ------------------------
    pc1 = pca_df["PC1"]
    pc2 = pca_df["PC2"]

    thr_pc1 = np.percentile(np.abs(pc1), 95)
    thr_pc2 = np.percentile(np.abs(pc2), 95)

    is_outlier = (np.abs(pc1) > thr_pc1) | (np.abs(pc2) > thr_pc2)

    # ------------------------
    # Plot PCA
    # ------------------------
    plt.figure(figsize=(7, 6))

    colors = {"low": "#1f77b4", "high": "#d62728"}

    for grp in ["low", "high"]:
        sub = pca_df[pca_df["risk_group"] == grp]
        plt.scatter(
            sub["PC1"],
            sub["PC2"],
            label=grp,
            c=colors[grp],
            s=50,
            alpha=0.8,
            edgecolor="k"
        )

    # ------------------------
    # Ajouter labels uniquement sur outliers
    # ------------------------
    for sample_id, row in pca_df[is_outlier].iterrows():
        plt.text(
            row["PC1"],
            row["PC2"],
            sample_id,
            fontsize=8,
            ha="left",
            va="bottom"
        )

    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    plt.title("PCA des patients colorée par groupe de risque (OOF)")
    plt.legend(title="Risk group")

    plt.tight_layout()

    # ------------------------
    # Sauvegarde de la figure
    # ------------------------
    out_fig = "reports/results/pca_risk_oof_with_outliers.png"
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Figure enregistrée : {out_fig}")

    print("Fichiers écrits dans reports/results/:")
    print("- patients_with_oof_scores_and_group.csv")
    print("- pca_with_risk.csv")

        # ======================================================
    # PCA avec GRADIENT de score de risque (continu)
    # ======================================================
    plt.figure(figsize=(7, 6))
    pca_df["risk_score_z"] = zscore(pca_df["risk_score"])
    sc = plt.scatter(
    pca_df["PC1"],
    pca_df["PC2"],
    c=pca_df["risk_score_z"],
    cmap="coolwarm",
    s=60,
    edgecolor="k"
)

    # Labels uniquement sur outliers
    for sample_id, row in pca_df[is_outlier].iterrows():
        plt.text(
            row["PC1"],
            row["PC2"],
            sample_id,
            fontsize=8,
            ha="left",
            va="bottom"
        )

    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    plt.title("PCA des patients – gradient du score de risque (OOF)")

    cbar = plt.colorbar(sc)
    cbar.set_label("Risk score (out-of-fold)")

    plt.tight_layout()

    out_fig_grad = "reports/results/pca_risk_oof_gradient.png"
    plt.savefig(out_fig_grad, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Figure enregistrée : {out_fig_grad}")



if __name__ == "__main__":
    main()
