"""BigQuery access with safety rails: dry runs, per-query byte caps, total budget, retries, logging."""
from __future__ import annotations

import logging
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any

from chainfee.config import BQSettings, load_bq_settings

log = logging.getLogger("chainfee.bq")

DATASET_ID = "bigquery-public-data.goog_blockchain_ethereum_mainnet_us"


class BudgetExceeded(RuntimeError):
    pass


class CredentialsMissing(RuntimeError):
    pass


def detect_project(settings: BQSettings) -> str:
    if settings.project_id:
        return settings.project_id
    if shutil.which("gcloud"):
        try:
            out = subprocess.run(
                ["gcloud", "config", "get-value", "project"],
                capture_output=True, text=True, timeout=30,
            ).stdout.strip()
            if out and out != "(unset)":
                log.info("GCP_PROJECT_ID not set; using active gcloud project %s", out)
                return out
        except Exception:  # pragma: no cover
            pass
    try:
        import google.auth

        _, proj = google.auth.default()
        if proj:
            return proj
    except Exception:
        pass
    raise CredentialsMissing(
        "No billing project. Set GCP_PROJECT_ID in .env or run `gcloud config set project <ID>`."
    )


def verify_credentials():
    import google.auth
    from google.auth.exceptions import DefaultCredentialsError

    try:
        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    except DefaultCredentialsError as e:
        raise CredentialsMissing(
            "Application Default Credentials not found. Run:\n"
            "  gcloud auth application-default login"
        ) from e
    import google.auth.transport.requests

    if hasattr(creds, "with_quota_project"):
        creds = creds.with_quota_project(None)
    creds.refresh(google.auth.transport.requests.Request())
    return creds


@dataclass
class QueryRecord:
    label: str
    job_id: str | None
    dry_run_bytes: int
    bytes_processed: int | None = None
    bytes_billed: int | None = None
    cache_hit: bool | None = None
    location: str | None = None
    sql_file: str | None = None
    seconds: float | None = None


@dataclass
class SafeBigQuery:
    settings: BQSettings = field(default_factory=load_bq_settings)
    client: Any = None
    project: str | None = None
    location: str | None = None
    spent_bytes: int = 0
    records: list[QueryRecord] = field(default_factory=list)

    def connect(self) -> "SafeBigQuery":
        from google.cloud import bigquery

        creds = verify_credentials()
        self.project = detect_project(self.settings)
        self.client = bigquery.Client(project=self.project, credentials=creds)
        self.location = self.resolve_location()
        log.info("BigQuery billing project=%s, dataset location=%s", self.project, self.location)
        return self

    def resolve_location(self) -> str:
        ds = self.client.get_dataset(DATASET_ID)
        actual = ds.location
        if self.settings.location.upper() != "AUTO" and self.settings.location != actual:
            log.warning("BQ_LOCATION=%s differs from dataset location %s; using dataset location",
                        self.settings.location, actual)
        return actual

    # ---------------------------------------------------------------- queries
    def dry_run(self, sql: str, params: list | None = None) -> int:
        from google.cloud import bigquery

        cfg = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False, query_parameters=params or [])
        job = self.client.query(sql, job_config=cfg, location=self.location)
        return int(job.total_bytes_processed or 0)

    def check_budget(self, est_bytes: int, label: str) -> None:
        gib = est_bytes / 1024**3
        if est_bytes > self.settings.max_bytes_billed:
            raise BudgetExceeded(
                f"[{label}] dry run estimates {gib:.2f} GiB > per-query cap "
                f"{self.settings.max_bytes_billed / 1024**3:.2f} GiB"
            )
        if self.spent_bytes + est_bytes > self.settings.total_bytes_budget:
            raise BudgetExceeded(
                f"[{label}] would bring session total to {(self.spent_bytes + est_bytes) / 1024**3:.2f} GiB "
                f"> budget {self.settings.total_bytes_budget / 1024**3:.2f} GiB"
            )

    def run(self, sql: str, label: str, params: list | None = None, sql_file: str | None = None,
            retries: int = 3, to_arrow: bool = True):
        """Dry-run, enforce budget, execute with maximum_bytes_billed, return Arrow table + record."""
        from google.api_core import exceptions as gexc
        from google.cloud import bigquery

        est = self.dry_run(sql, params)
        log.info("[%s] dry run: %.3f GiB (%d bytes)", label, est / 1024**3, est)
        self.check_budget(est, label)

        # Small cushion over the estimate for billing granularity, never above the configured cap.
        cap = min(self.settings.max_bytes_billed, max(int(est * 1.2) + 100 * 1024**2, 10 * 1024**2))
        cfg = bigquery.QueryJobConfig(maximum_bytes_billed=cap, query_parameters=params or [])
        transient = (gexc.ServiceUnavailable, gexc.InternalServerError, gexc.TooManyRequests,
                     gexc.GatewayTimeout, ConnectionError, TimeoutError)
        last_exc: Exception | None = None
        for attempt in range(1, retries + 1):
            t0 = time.time()
            try:
                job = self.client.query(sql, job_config=cfg, location=self.location)
                log.info("[%s] job %s started (attempt %d, max_bytes_billed=%d)", label, job.job_id, attempt, cap)
                result = job.result(timeout=1800)
                if to_arrow:
                    try:
                        table = result.to_arrow(create_bqstorage_client=True)
                    except Exception:
                        table = result.to_arrow(create_bqstorage_client=False)
                else:
                    table = result
                rec = QueryRecord(
                    label=label, job_id=job.job_id, dry_run_bytes=est,
                    bytes_processed=int(job.total_bytes_processed or 0),
                    bytes_billed=int(job.total_bytes_billed or 0),
                    cache_hit=bool(job.cache_hit), location=job.location,
                    sql_file=sql_file, seconds=round(time.time() - t0, 2),
                )
                self.spent_bytes += rec.bytes_billed or 0
                self.records.append(rec)
                log.info("[%s] job %s done: processed=%.3f GiB billed=%.3f GiB in %.1fs",
                         label, job.job_id, rec.bytes_processed / 1024**3, rec.bytes_billed / 1024**3, rec.seconds)
                return table, rec
            except transient as e:  # retry transient failures only
                last_exc = e
                wait = 5 * 2 ** (attempt - 1)
                log.warning("[%s] transient error (%s); retrying in %ds", label, e, wait)
                time.sleep(wait)
        raise RuntimeError(f"[{label}] query failed after {retries} attempts") from last_exc
