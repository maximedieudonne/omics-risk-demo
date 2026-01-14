# scripts/step3_survival_kaplan_meier.py
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from lifelines import KaplanMeierFitter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("step3")


def main() -> None:
    surv_path = Path("data/processed/survival_metadata.tsv")
    surv = pd.read_csv(surv_path, sep="\t")

    logger.info(
        "Loaded survival data: %d samples, %d events",
        surv.shape[0],
        surv["os_status"].sum(),
    )

    kmf = KaplanMeierFitter()

    plt.figure()
    kmf.fit(
        durations=surv["os_time"],
        event_observed=surv["os_status"],
        label="Overall survival",
    )

    kmf.plot_survival_function(ci_show=True)
    plt.xlabel("Time (days)")
    plt.ylabel("Survival probability")
    plt.title("Kaplan–Meier: overall survival")
    plt.tight_layout()

    out = Path("reports/figures")
    out.mkdir(parents=True, exist_ok=True)
    plt.savefig(out / "kaplan_meier_overall.png", dpi=150)

    logger.info("Kaplan–Meier plot saved.")


if __name__ == "__main__":
    main()
