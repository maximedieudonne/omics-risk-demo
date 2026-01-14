# scripts/step2_build_survival_metadata.py
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from omics_risk.data.geo import (
    load_counts_matrix,
    load_soft_metadata,
    harmonize_metadata_to_counts,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("step2")


def main() -> None:
    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------
    counts_gz = Path("/mnt/e/GEO/GSE79668/GSE79668/suppl/GSE79668_51_tumors_sharedgenecounts.txt.gz")
    soft_gz = Path("/mnt/e/GEO/GSE79668/GSE79668/soft/GSE79668_family.soft.gz")

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    counts = load_counts_matrix(counts_gz)
    meta = load_soft_metadata(soft_gz)

    # Align metadata to counts (may drop unmatched columns)
    meta_aligned = harmonize_metadata_to_counts(counts, meta)

    # ------------------------------------------------------------------
    # Handle unmatched count columns explicitly
    # ------------------------------------------------------------------
    aligned_sample_ids = set(meta_aligned["sample_id"])
    count_sample_ids = set(counts.columns.astype(str))

    missing_meta = sorted(count_sample_ids - aligned_sample_ids)

    if missing_meta:
        logger.warning(
            "Dropping %d count samples without metadata: %s",
            len(missing_meta),
            missing_meta,
        )
        # Drop these columns from counts to keep everything consistent
        counts = counts.drop(columns=missing_meta)

    # ------------------------------------------------------------------
    # Build minimal survival dataframe
    # ------------------------------------------------------------------
    surv_df = meta_aligned.copy()

    # Event status: 1 = Dead, 0 = Alive
    surv_df["os_status"] = (
        surv_df["patient_survival_status"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"dead": 1, "alive": 0})
    )

    # Survival time (days)
    surv_df["os_time"] = pd.to_numeric(
        surv_df["survival_time_days"], errors="coerce"
    )

    # Keep only minimal columns
    surv_df = surv_df[
        ["sample_id", "internal_id", "os_status", "os_time"]
    ]

    # ------------------------------------------------------------------
    # Safety checks
    # ------------------------------------------------------------------
    if surv_df["os_status"].isna().any():
        bad = surv_df[surv_df["os_status"].isna()]
        raise ValueError(
            f"os_status missing for {len(bad)} samples:\n{bad[['sample_id']]}"
        )

    if surv_df["os_time"].isna().any():
        bad = surv_df[surv_df["os_time"].isna()]
        raise ValueError(
            f"os_time missing for {len(bad)} samples:\n{bad[['sample_id']]}"
        )

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    surv_df.to_csv(out_dir / "survival_metadata.tsv", sep="\t", index=False)
    counts.to_csv(out_dir / "counts_aligned.tsv", sep="\t")

    logger.info(
        "Survival metadata ready: %d samples, %d events",
        surv_df.shape[0],
        surv_df["os_status"].sum(),
    )
    logger.info("Wrote: %s", out_dir / "survival_metadata.tsv")
    logger.info("Wrote: %s", out_dir / "counts_aligned.tsv")


if __name__ == "__main__":
    main()
