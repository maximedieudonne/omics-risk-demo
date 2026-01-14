# scripts/step1_geo_explore_and_export.py
from __future__ import annotations

import logging
from pathlib import Path

from omics_risk.data.geo import (
    export_tsv,
    harmonize_metadata_to_counts,
    load_counts_matrix,
    load_soft_metadata,
    peek_gz_text,
    summarize_counts_qc,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("step1")


def main() -> None:
    counts_gz = Path("/mnt/e/GEO/GSE79668/GSE79668/suppl/GSE79668_51_tumors_sharedgenecounts.txt.gz")
    soft_gz = Path("/mnt/e/GEO/GSE79668/GSE79668/soft/GSE79668_family.soft.gz")

    # 1) Peek (exploration brute)
    logger.info("=== PEEK counts file ===")
    # Load a small preview as DataFrame for clean display
    preview = load_counts_matrix(counts_gz).iloc[:10, :8]
    logger.info("=== COUNTS PREVIEW (aligned) ===\n%s", preview.to_string())

    # 2) Load counts
    counts = load_counts_matrix(counts_gz)

    # 3) QC metrics
    qc = summarize_counts_qc(counts)
    logger.info("=== QC summary (top 5 by library_size) ===")
    logger.info("\n%s", qc.head(5).to_string())

    # 4) Load metadata from SOFT
    meta = load_soft_metadata(soft_gz)

    # 5) Harmonize metadata to counts columns (very important)
    meta_aligned = harmonize_metadata_to_counts(counts, meta)

    # Create output directories if needed
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("reports/qc").mkdir(parents=True, exist_ok=True)

    # 6) Export
    export_tsv(counts, Path("data/processed/counts.tsv"))
    # metadata.tsv should be sample-level; use index=False style is OK, but we keep index for traceability
    meta.to_csv("data/processed/metadata.tsv", sep="\t", index=False)
    meta_aligned.to_csv("data/processed/metadata_aligned.tsv", sep="\t", index=False)
    qc.to_csv("reports/qc/sample_qc.tsv", sep="\t", index=True)

    logger.info("Done.")


if __name__ == "__main__":
    main()
