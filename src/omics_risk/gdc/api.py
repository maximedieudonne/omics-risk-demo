"""
GDC API client.

This module provides a thin, typed wrapper around the GDC REST API
for querying projects, cases, and files metadata.

Official API documentation:
https://docs.gdc.cancer.gov/API/Users_Guide/Getting_Started/
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Iterable, List, Optional

import requests

logger = logging.getLogger(__name__)

GDC_BASE_URL = "https://api.gdc.cancer.gov"
DEFAULT_TIMEOUT = 30


class GDCAPIError(RuntimeError):
    """Raised when the GDC API returns an error response."""


def _post(
    endpoint: str,
    payload: Dict[str, Any],
    timeout: int = DEFAULT_TIMEOUT,
) -> Dict[str, Any]:
    """
    Internal helper for POST requests to GDC API.
    """
    url = f"{GDC_BASE_URL}/{endpoint.lstrip('/')}"
    logger.debug("POST %s", url)
    logger.debug("Payload: %s", json.dumps(payload, indent=2))

    response = requests.post(url, json=payload, timeout=timeout)

    if not response.ok:
        raise GDCAPIError(
            f"GDC API error {response.status_code}: {response.text}"
        )

    return response.json()


def _filters_project(project_id: str) -> Dict[str, Any]:
    return {
        "op": "=",
        "content": {
            "field": "cases.project.project_id",
            "value": project_id,
        },
    }


def _filters_and(filters: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "op": "and",
        "content": list(filters),
    }


def list_projects() -> List[Dict[str, Any]]:
    """
    List all GDC projects.

    Returns
    -------
    list of dict
        Project metadata.
    """
    payload = {
        "size": 1000,
        "fields": [
            "project_id",
            "name",
            "primary_site",
            "program.name",
        ],
    }

    data = _post("projects", payload)
    return data["data"]["hits"]


def query_files(
    project_id: str,
    data_category: str = "Transcriptome Profiling",
    data_type: str = "Gene Expression Quantification",
    workflow_type: str = "HTSeq - Counts",
    experimental_strategy: str = "RNA-Seq",
    fields: Optional[List[str]] = None,
    size: int = 5000,
) -> List[Dict[str, Any]]:
    """
    Query file metadata for a given project.

    Typical use: RNA-seq HTSeq counts.

    Parameters
    ----------
    project_id : str
        TCGA project ID (e.g. "TCGA-CHOL")
    data_category : str
        GDC data category.
    data_type : str
        GDC data type.
    workflow_type : str
        Workflow type (e.g. HTSeq - Counts).
    experimental_strategy : str
        Experimental strategy (e.g. RNA-Seq).
    fields : list of str, optional
        Fields to return.
    size : int
        Maximum number of files.

    Returns
    -------
    list of dict
        File metadata records.
    """
    if fields is None:
        fields = [
            "file_id",
            "file_name",
            "data_category",
            "data_type",
            "workflow_type",
            "experimental_strategy",
            "cases.case_id",
            "cases.submitter_id",
            "cases.samples.sample_type",
            "cases.samples.submitter_id",
        ]

    filters = _filters_and(
        [
            _filters_project(project_id),
            {
                "op": "=",
                "content": {"field": "data_category", "value": data_category},
            },
            {
                "op": "=",
                "content": {"field": "data_type", "value": data_type},
            },
            {
                "op": "=",
                "content": {
                    "field": "experimental_strategy",
                    "value": experimental_strategy,
                },
            },
            {
                "op": "=",
                "content": {
                    "field": "analysis.workflow_type",
                    "value": workflow_type,
                },
            },
        ]
    )

    payload = {
        "filters": filters,
        "fields": fields,
        "format": "JSON",
        "size": size,
    }

    data = _post("files", payload)
    hits = data["data"]["hits"]

    logger.info(
        "Found %d files for project %s", len(hits), project_id
    )

    return hits


def query_clinical_cases(
    project_id: str,
    fields: Optional[List[str]] = None,
    size: int = 5000,
) -> List[Dict[str, Any]]:
    """
    Query clinical case-level data for a project.

    Parameters
    ----------
    project_id : str
        TCGA project ID.
    fields : list of str, optional
        Fields to return.
    size : int
        Maximum number of cases.

    Returns
    -------
    list of dict
        Case-level clinical records.
    """
    if fields is None:
        fields = [
            "case_id",
            "submitter_id",
            "demographic.gender",
            "demographic.race",
            "demographic.ethnicity",
            "diagnoses.age_at_diagnosis",
            "diagnoses.vital_status",
            "diagnoses.days_to_death",
            "diagnoses.days_to_last_follow_up",
        ]

    payload = {
        "filters": _filters_project(project_id),
        "fields": fields,
        "format": "JSON",
        "size": size,
    }

    data = _post("cases", payload)
    hits = data["data"]["hits"]

    logger.info(
        "Found %d clinical cases for project %s",
        len(hits),
        project_id,
    )

    return hits


def extract_file_ids(files: List[Dict[str, Any]]) -> List[str]:
    """
    Extract file_id list from file metadata.

    Useful for manifest generation.

    Parameters
    ----------
    files : list of dict
        Output of `query_files`.

    Returns
    -------
    list of str
        File UUIDs.
    """
    return [f["file_id"] for f in files]


def extract_case_to_sample_map(
    files: List[Dict[str, Any]],
) -> Dict[str, Dict[str, str]]:
    """
    Build a mapping from case_id to sample metadata.

    Returns
    -------
    dict
        case_id -> {sample_type, sample_submitter_id}
    """
    mapping: Dict[str, Dict[str, str]] = {}

    for f in files:
        for case in f.get("cases", []):
            case_id = case.get("case_id")
            samples = case.get("samples", [])
            if not samples:
                continue

            sample = samples[0]
            mapping[case_id] = {
                "sample_type": sample.get("sample_type"),
                "sample_submitter_id": sample.get("submitter_id"),
            }

    return mapping
