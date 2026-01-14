# src/omics_risk/data/geo.py
from __future__ import annotations

import gzip
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GEOPaths:
    counts_gz: Path
    soft_gz: Path


def peek_gz_text(path: Path, n_lines: int = 30) -> List[str]:
    """Return the first n lines of a .gz text file (decoded as UTF-8)."""
    lines: List[str] = []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for _ in range(n_lines):
            line = f.readline()
            if not line:
                break
            lines.append(line.rstrip("\n"))
    return lines



def load_counts_matrix(
    path: Path,
    sep: str = "\t",
    index_col: int = 0,
) -> pd.DataFrame:
    """
    Load a gene-by-sample raw counts matrix from a GEO supplementary file.

    Expected:
    - rows: genes/features
    - columns: samples (often GSM IDs or sample names)
    - values: non-negative integers (raw counts)
    """
    logger.info("Loading counts matrix: %s", path)
    df = pd.read_csv(path, sep=sep, compression="gzip", header=0, index_col=index_col)

    # Basic sanity checks
    if df.shape[0] < 1000 or df.shape[1] < 5:
        logger.warning("Matrix looks small: shape=%s. Check input format.", df.shape)

    # Ensure numeric
    df = df.apply(pd.to_numeric, errors="coerce")
    n_na = int(df.isna().sum().sum())
    if n_na > 0:
        raise ValueError(f"Counts matrix contains {n_na} non-numeric values (NaNs).")

    # Ensure counts are integers >= 0
    if (df < 0).any().any():
        raise ValueError("Counts matrix contains negative values (not raw counts).")

    # Check integer-ness (allowing dtype float that represent integers)
    frac = (df % 1).to_numpy().sum()
    if frac != 0:
        logger.warning("Some values are not integers. This may be normalized data, not raw counts.")

    # Drop duplicated genes if any (keep first occurrence)
    if df.index.duplicated().any():
        n_dup = int(df.index.duplicated().sum())
        logger.warning("Found %d duplicated gene IDs in index; keeping first occurrence.", n_dup)
        df = df[~df.index.duplicated(keep="first")]

    logger.info("Counts matrix loaded: %d genes x %d samples", df.shape[0], df.shape[1])
    return df


def summarize_counts_qc(counts: pd.DataFrame) -> pd.DataFrame:
    """
    Produce simple QC metrics per sample:
    - library_size (sum of counts)
    - genes_detected (number of genes with count > 0)
    - pct_zeros
    """
    library_size = counts.sum(axis=0)
    genes_detected = (counts > 0).sum(axis=0)
    pct_zeros = (counts == 0).sum(axis=0) / counts.shape[0] * 100.0

    qc = pd.DataFrame(
        {
            "library_size": library_size.astype("int64"),
            "genes_detected": genes_detected.astype("int64"),
            "pct_zeros": pct_zeros,
        }
    ).sort_values("library_size", ascending=False)

    return qc


_SOFT_SAMPLE_RE = re.compile(r"^\^SAMPLE\s*=\s*(GSM\d+)\s*$")


def load_soft_metadata(path: Path) -> pd.DataFrame:
    """
    Parse GEO SOFT family file and return sample-level metadata.

    We extract for each GSM:
    - title
    - source_name_ch1 (if present)
    - characteristics_ch1 (many key:value lines)
    - and keep any other '!Sample_*' fields as raw columns where helpful.
    """
    logger.info("Parsing SOFT metadata: %s", path)

    samples: List[Dict[str, str]] = []
    current: Optional[Dict[str, str]] = None
    current_gsm: Optional[str] = None
    characteristics: List[str] = []

    def flush_current() -> None:
        nonlocal current, current_gsm, characteristics
        if current is None or current_gsm is None:
            return
        # Join characteristics lines (we will also parse into key/value columns later)
        current["characteristics_ch1_raw"] = " | ".join(characteristics)
        samples.append(current)
        current = None
        current_gsm = None
        characteristics = []

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")

            m = _SOFT_SAMPLE_RE.match(line)
            if m:
                # new sample starts
                flush_current()
                current_gsm = m.group(1)
                current = {"gsm": current_gsm}
                continue

            if current is None:
                continue  # still in SERIES header

            # Typical fields:
            # !Sample_title = ...
            # !Sample_source_name_ch1 = ...
            # !Sample_characteristics_ch1 = key: value
            if line.startswith("!Sample_"):
                if line.startswith("!Sample_characteristics_ch1"):
                    _, val = line.split("=", 1)
                    characteristics.append(val.strip())
                else:
                    key, val = line.split("=", 1)
                    key = key.strip().replace("!Sample_", "").lower()
                    current[key] = val.strip()

    flush_current()

    if not samples:
        raise ValueError("No samples parsed from SOFT file. Check file content/format.")

    meta = pd.DataFrame(samples)
    # Try to extract internal sample ID (e.g. T_07_06_A104a) from title or source_name
        # Extract internal sample ID (e.g. T_07_07_A082a)
    def extract_internal_id(row: pd.Series) -> Optional[str]:
        """
        GEO GSE79668 pattern:
        !Sample_title = T_07_07_A082a_SL11228

        Counts columns:
        T_07_07_A082a

        We therefore extract ONLY the T_XX_XX_XXXX[a-z] prefix.
        """

        pattern = r"(T_\d{2}_\d{2}_[A-Z0-9]+[a-z])"

        # 1) Sample title (PRIMARY)
        title = row.get("title")
        if isinstance(title, str):
            m = re.search(pattern, title)
            if m:
                return m.group(1)

        # 2) characteristics (fallback)
        raw = row.get("characteristics_ch1_raw")
        if isinstance(raw, str):
            m = re.search(pattern, raw)
            if m:
                return m.group(1)

        # 3) source_name (fallback)
        source = row.get("source_name_ch1")
        if isinstance(source, str):
            m = re.search(pattern, source)
            if m:
                return m.group(1)

        return None


    meta["internal_id"] = meta.apply(extract_internal_id, axis=1)

    # Safety check: ensure internal IDs were found
    missing = meta["internal_id"].isna().sum()
    if missing > 0:
        logger.warning(
            "Internal sample ID not found for %d samples.", missing
        )

    # Parse characteristics "key: value" into separate columns when possible
    # Example: "age: 52" -> column 'age' = '52'
    # Parse characteristics into separate columns (robust to spacing and "::")
        # Parse characteristics "key: value" into separate columns (robust)
    rows = []
    for _, row in meta.iterrows():
        gsm = str(row["gsm"]).strip()
        raw = row.get("characteristics_ch1_raw", "")
        raw = "" if pd.isna(raw) else str(raw)

        kvs: Dict[str, str] = {}

        # Split on "|" no matter the spacing around it
        parts = re.split(r"\s*\|\s*", raw.strip()) if raw else []

        for part in parts:
            part = part.strip()
            if not part or ":" not in part:
                continue

            k, v = part.split(":", 1)  # split only on first ":"
            k = k.strip().lower()

            # Normalize key: spaces -> underscore, remove parentheses, etc.
            k = k.replace("(", " ").replace(")", " ")
            k = re.sub(r"\s+", "_", k)                 # collapse whitespace to "_"
            k = re.sub(r"[^a-z0-9_]+", "", k)          # keep only a-z, 0-9, "_"
            k = re.sub(r"_+", "_", k).strip("_")       # remove duplicate "_" and trim

            # Normalize value: handle ":: 393" -> "393"
            v = v.strip()
            v = re.sub(r"^:+\s*", "", v)               # remove leading ":"(s) and spaces

            if k:
                kvs[k] = v

        kvs["gsm"] = gsm
        rows.append(kvs)

    char_df = pd.DataFrame(rows)

    # Join is safer than merge here (align by GSM index)
    meta = meta.copy()
    meta["gsm"] = meta["gsm"].astype(str).str.strip()

    char_df["gsm"] = char_df["gsm"].astype(str).str.strip()
    char_df = char_df.set_index("gsm")

    meta = meta.set_index("gsm").join(char_df, how="left").reset_index()
    meta = meta.drop(columns=["characteristics_ch1_raw"], errors="ignore")

    # Debug logs: confirm it worked
    created_cols = [c for c in char_df.columns if c != "gsm"]
    logger.info("Parsed %d characteristic columns (example: %s)", len(created_cols), created_cols[:10])
    logger.info("Non-null counts (top 10):\n%s", meta[created_cols].notna().sum().sort_values(ascending=False).head(10).to_string())
    logger.info("SOFT metadata parsed: %d samples, %d columns", meta.shape[0], meta.shape[1])
    return meta


def harmonize_metadata_to_counts(
    counts: pd.DataFrame,
    meta: pd.DataFrame,
) -> pd.DataFrame:
    """
    Align metadata rows to counts columns.

    Handles cases where counts columns have suffixes like:
    - _1, _2, _3 (technical replicates)
    while SOFT contains only the base sample ID.
    """
    cols = counts.columns.astype(str).tolist()
    meta = meta.copy()

    if "internal_id" not in meta.columns:
        logger.warning("Metadata has no internal_id column.")
        return meta

    # Build mapping: base_id -> metadata row
    meta = meta.dropna(subset=["internal_id"])
    meta = meta.set_index("internal_id")

    aligned_rows = []

    for col in cols:
        # Remove replicate suffix (_1, _2, _3, etc.)
        base_id = re.sub(r"_[0-9]+$", "", col)

        if base_id not in meta.index:
            logger.warning("No metadata found for count column: %s", col)
            continue

        row = meta.loc[base_id].copy()
        row["internal_id"] = base_id 
        row["sample_id"] = col  # keep full column name
        aligned_rows.append(row)

    if not aligned_rows:
        logger.warning("No samples could be aligned between counts and metadata.")
        return meta.reset_index()

    aligned = pd.DataFrame(aligned_rows).reset_index(drop=True)

    logger.info(
        "Metadata aligned using internal sample IDs (with replicate suffix handling)."
    )
    return aligned




def export_tsv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=True)
    logger.info("Wrote: %s", path)
