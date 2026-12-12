#!/usr/bin/env python
"""Verify gcloud, billing project, ADC and access to the public Ethereum dataset."""
from __future__ import annotations

import shutil
import subprocess
import sys

from chainfee.config import load_bq_settings
from chainfee.data.bq import DATASET_ID, CredentialsMissing, detect_project, verify_credentials


def main() -> int:
    ok = True
    if shutil.which("gcloud"):
        print(subprocess.run(["gcloud", "--version"], capture_output=True, text=True).stdout.splitlines()[0])
    else:
        print("WARN: gcloud CLI not installed (only needed for `gcloud auth application-default login`).")
    settings = load_bq_settings()
    try:
        creds = verify_credentials()
        print("OK: Application Default Credentials available")
    except CredentialsMissing as e:
        print(f"FAIL: {e}")
        return 1
    try:
        project = detect_project(settings)
        print(f"OK: billing project = {project}")
    except CredentialsMissing as e:
        print(f"FAIL: {e}")
        return 1
    from google.cloud import bigquery

    client = bigquery.Client(project=project, credentials=creds)
    ds = client.get_dataset(DATASET_ID)
    print(f"OK: dataset {DATASET_ID} reachable; location={ds.location}")
    job = client.query("SELECT 1 AS x", job_config=bigquery.QueryJobConfig(dry_run=True), location=ds.location)
    print(f"OK: dry-run permitted in project {project} (bytes={job.total_bytes_processed})")
    print(f"Per-query cap {settings.max_bytes_billed / 1024**3:.1f} GiB; total budget "
          f"{settings.total_bytes_budget / 1024**3:.1f} GiB; months={settings.data_months}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
