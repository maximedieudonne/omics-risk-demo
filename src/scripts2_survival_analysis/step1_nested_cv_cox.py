# 02_nested_cv_cox.py
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from sksurv.util import Surv
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored

from pathlib import Path

from omics_risk.survival.config_survival import (
    MIN_COUNTS, MIN_SAMPLES_PROP, TOP_VAR_GENES, USE_LOG1P,
    OUTER_FOLDS, INNER_FOLDS, REPEATS,
    L1_RATIOS, ALPHAS, RANDOM_STATE
)

from omics_risk.paths import EXPR_PATH, CLIN_PATH, RESULTS_DIR

def log_transform(X: pd.DataFrame) -> pd.DataFrame:
    # log2(count+1) - ok si tu pars de counts bruts (simple, pas DESeq2-VST)
    return np.log2(X + 1.0)

def filter_genes_unsupervised(X_train: pd.DataFrame) -> list[str]:
    """
    Filtrage fait UNIQUEMENT sur X_train.
    Retourne la liste des gènes retenus.
    """
    X = X_train

    # 1) gènes suffisamment exprimés dans une proportion minimale de patients
    min_samples = max(1, int(np.ceil(MIN_SAMPLES_PROP * X.shape[0])))
    expressed = (X >= MIN_COUNTS).sum(axis=0) >= min_samples
    X = X.loc[:, expressed]

    if X.shape[1] == 0:
        raise RuntimeError("Après filtrage expression, il ne reste aucun gène.")

    # 2) top gènes les plus variables (variance)
    variances = X.var(axis=0, ddof=1)
    top = variances.sort_values(ascending=False).head(min(TOP_VAR_GENES, X.shape[1])).index.tolist()
    return top

def fit_best_model_inner_cv(X_train: pd.DataFrame, y_train_struct, event_train: np.ndarray):
    """
    Retourne (best_l1_ratio, best_alpha, fitted_scaler, fitted_model)
    Entraîne sur TOUT le train externe avec les hyperparams choisis.
    """
    inner_cv = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    best_score = -np.inf
    best_params = None

    # IMPORTANT: standardisation doit être apprise dans chaque split interne
    for l1 in L1_RATIOS:
        for alpha in ALPHAS:
            scores = []
            for tr_idx, va_idx in inner_cv.split(X_train, event_train):
                X_tr = X_train.iloc[tr_idx]
                X_va = X_train.iloc[va_idx]
                y_tr = y_train_struct[tr_idx]
                y_va = y_train_struct[va_idx]

                scaler = StandardScaler(with_mean=True, with_std=True)
                X_tr_s = scaler.fit_transform(X_tr.values)
                X_va_s = scaler.transform(X_va.values)

                model = CoxnetSurvivalAnalysis(l1_ratio=l1, alphas=[alpha], max_iter=100000)
                model.fit(X_tr_s, y_tr)

                # risk score = linear predictor
                risk_va = model.predict(X_va_s)
                cidx = concordance_index_censored(y_va["event"], y_va["time"], risk_va)[0]
                scores.append(cidx)

            mean_score = float(np.mean(scores))
            if mean_score > best_score:
                best_score = mean_score
                best_params = (l1, alpha)

    # Refit sur tout le train externe avec best hyperparams
    best_l1, best_alpha = best_params
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_train_s = scaler.fit_transform(X_train.values)
    model = CoxnetSurvivalAnalysis(l1_ratio=best_l1, alphas=[best_alpha], max_iter=100000)
    model.fit(X_train_s, y_train_struct)

    return best_l1, best_alpha, best_score, scaler, model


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




def main():
    expr_path = Path("/mnt/d/Callisto/repo/omics-risk-demo/data/processed/counts_aligned.tsv")
    clin_path = Path("/mnt/d/Callisto/repo/omics-risk-demo/data/processed/survival_metadata.tsv")
    X, clin = load_data(expr_path, clin_path)
    if USE_LOG1P:
        X = log_transform(X)

    # y structuré pour scikit-survival
    y_struct = Surv.from_arrays(event=clin["os_status"].astype(bool).values, time=clin["os_time"].values)
    event = clin["os_status"].values

    n_events = event.sum()
    print("Nombre d'événements :", n_events)
    max_folds = min(OUTER_FOLDS, n_events)

    n = X.shape[0]
    oof_risk = pd.Series(index=X.index, dtype=float)  # out-of-fold risk score par patient
    outer_results = []

    for rep in range(REPEATS):
        outer_cv = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=RANDOM_STATE + rep)

        for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, event), start=1):
            X_train_raw = X.iloc[train_idx]
            X_test_raw = X.iloc[test_idx]
            y_train = y_struct[train_idx]
            y_test = y_struct[test_idx]
            event_train = event[train_idx]

            # 1) filtrage gènes sur train uniquement
            genes = filter_genes_unsupervised(X_train_raw)
            X_train = X_train_raw[genes]
            X_test = X_test_raw[genes]

            # 2) choix hyperparamètres via CV interne + refit
            best_l1, best_alpha, inner_cidx, scaler, model = fit_best_model_inner_cv(
                X_train, y_train, event_train
            )

            # 3) évaluation sur test externe
            X_test_s = scaler.transform(X_test.values)
            risk_test = model.predict(X_test_s)

            cidx_test = concordance_index_censored(y_test["event"],y_test["time"],risk_test)[0]

            # 4) stocker les scores out-of-fold
            oof_risk.iloc[test_idx] = risk_test

            outer_results.append({
                "repeat": rep + 1,
                "fold": fold,
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "n_genes": int(len(genes)),
                "best_l1_ratio": float(best_l1),
                "best_alpha": float(best_alpha),
                "inner_cindex": float(inner_cidx),
                "outer_cindex": float(cidx_test),
            })

            print(f"[rep {rep+1}/{REPEATS} fold {fold}/{OUTER_FOLDS}] "
                  f"genes={len(genes)} best(l1={best_l1}, alpha={best_alpha:.4g}) "
                  f"innerC={inner_cidx:.3f} outerC={cidx_test:.3f}")

    res_df = pd.DataFrame(outer_results)

    # Create output directories if needed
    Path("reports/results").mkdir(parents=True, exist_ok=True)
    Path("reports/qc").mkdir(parents=True, exist_ok=True)
    res_df.to_csv("reports/results/nested_cv_results.csv", index=False)
    oof_risk.to_csv("reports/results/oof_risk_scores.csv", header=["risk_score"])

    print("\n=== Résumé performance externe ===")
    print(res_df["outer_cindex"].describe())
    print(f"Mean outer C-index = {res_df['outer_cindex'].mean():.3f} "
          f"+/- {res_df['outer_cindex'].std():.3f}")

if __name__ == "__main__":
    main()
