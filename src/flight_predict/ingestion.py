"""Download and verify monthly flight archives from the official BTS source."""

import argparse
import hashlib
import json
import logging
import math
import re
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from http.client import HTTPException
from itertools import islice
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import BadZipFile

from flight_predict.bts_validation import inspect_archive

LOGGER = logging.getLogger(__name__)
SOURCE = "BTS Reporting Carrier On-Time Performance (1987-present)"
BASE_URL = "https://transtats.bts.gov/PREZIP/"
ARCHIVE_PREFIX = "On_Time_Reporting_Carrier_On_Time_Performance_1987_present"
GIB = 1024**3
CHUNK_SIZE = 1024**2
DEFAULT_RESERVE_BYTES = 23 * GIB
UNKNOWN_ZIP_BYTES = 128 * CHUNK_SIZE
METADATA_VERSION = 1
MAX_WORKERS = 3


def _month_parts(month: str) -> tuple[int, int]:
    if not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", month):
        raise ValueError(f"Expected a month in YYYY-MM format: {month!r}")
    year, number = map(int, month.split("-"))
    if year < 1987:
        raise ValueError("BTS coverage starts in 1987")
    return year, number


def month_range(start: str, end: str) -> list[str]:
    start_year, start_month = _month_parts(start)
    end_year, end_month = _month_parts(end)
    first = start_year * 12 + start_month - 1
    last = end_year * 12 + end_month - 1
    if last < first:
        raise ValueError("End month precedes start month")
    return [f"{index // 12:04d}-{index % 12 + 1:02d}" for index in range(first, last + 1)]


def archive_url(month: str) -> str:
    year, number = _month_parts(month)
    return f"{BASE_URL}{ARCHIVE_PREFIX}_{year}_{number}.zip"


def _retry(operation, month: str, attempts: int):
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except HTTPError as error:
            error.close()
            if error.code not in {408, 429, 500, 502, 503, 504} or attempt == attempts:
                raise
            reason = f"HTTP {error.code}"
        except (URLError, TimeoutError, HTTPException, ConnectionError) as error:
            if attempt == attempts:
                raise
            reason = type(error).__name__
        LOGGER.warning("%s retry %d/%d (%s)", month, attempt, attempts - 1, reason)
        time.sleep(min(2 ** (attempt - 1), 8))


def _verify_source(url: str) -> None:
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.netloc.lower() not in {"transtats.bts.gov", "www.transtats.bts.gov"}
        or not parsed.path.upper().startswith("/PREZIP/")
    ):
        raise ValueError("Archive request redirected outside the official BTS catalog")


def _content_length(response) -> int | None:
    header = response.headers.get("Content-Length")
    if header is None:
        return None
    size = int(header)
    if size <= 0:
        raise ValueError("Empty HTTP response")
    return size


def remote_size(month: str, timeout: float, attempts: int) -> int | None:
    url = archive_url(month)

    def probe() -> int | None:
        try:
            with urlopen(Request(url, method="HEAD"), timeout=timeout) as response:
                _verify_source(response.geturl())
                size = _content_length(response)
                if size is not None:
                    return size
        except HTTPError as error:
            if error.code not in {405, 501}:
                raise
            error.close()
        with urlopen(Request(url, headers={"Range": "bytes=0-0"}), timeout=timeout) as response:
            _verify_source(response.geturl())
            if response.status == 206:
                match = re.fullmatch(r"bytes 0-0/([1-9][0-9]*)", response.headers.get("Content-Range", ""))
                return int(match[1]) if match else None
            return _content_length(response)

    return _retry(probe, month, attempts)


def require_space(
    directory: Path, incoming_bytes: int, reserve_bytes: int, physical_volume: Path | None = None,
) -> int:
    free = shutil.disk_usage(directory).free
    if physical_volume is not None:
        free = min(free, shutil.disk_usage(physical_volume).free)
    required = incoming_bytes + reserve_bytes
    if free < required:
        raise ValueError(
            f"Insufficient disk space: free={free} B, required={required} B, missing={required - free} B"
        )
    return free


def _download(
    month: str, path: Path, expected_bytes: int | None, timeout: float,
    reserve_bytes: int, physical_volume: Path | None,
) -> tuple[str, str, int]:
    digest = hashlib.sha256()
    received = 0
    with urlopen(archive_url(month), timeout=timeout) as response:
        actual_url = response.geturl()
        _verify_source(actual_url)
        if response.status != 200:
            raise HTTPException(f"Unexpected download status: {response.status}")
        size = _content_length(response)
        if expected_bytes is not None and size is not None and expected_bytes != size:
            raise HTTPException("BTS response length changed after preflight")
        total_bytes = size if size is not None else expected_bytes
        require_space(path.parent, total_bytes or 0, reserve_bytes, physical_volume)
        with path.open("wb") as target:
            while chunk := response.read(CHUNK_SIZE):
                received += len(chunk)
                if total_bytes is not None and received > total_bytes:
                    raise HTTPException("Download exceeds the expected byte count")
                require_space(path.parent, len(chunk), reserve_bytes, physical_volume)
                target.write(chunk)
                digest.update(chunk)
                if received % (16 * CHUNK_SIZE) == 0:
                    LOGGER.info("%s progress %d/%s B", month, received, total_bytes or "?")
    if received == 0 or (total_bytes is not None and received != total_bytes):
        raise HTTPException("Incomplete archive download")
    return actual_url, digest.hexdigest(), received


def _write_json(path: Path, data: dict) -> None:
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".metadata-") as workdir:
        temporary = Path(workdir) / "result.json"
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)


def _read_cached(month: str, path: Path) -> dict | None:
    if path.is_symlink():
        raise ValueError(f"{month}: a symbolic link cannot be used as a verified archive")
    if not path.exists():
        return None
    receipt = path.with_suffix(".json")
    if not receipt.is_file():
        raise ValueError(f"{month}: existing archive has no verification receipt")
    metadata = json.loads(receipt.read_text(encoding="utf-8"))
    if (
        metadata.get("metadata_version") != METADATA_VERSION
        or metadata.get("month") != month or metadata.get("requested_url") != archive_url(month)
        or metadata.get("status") != "verified" or metadata.get("zip_bytes") != path.stat().st_size
    ):
        raise ValueError(f"{month}: existing archive disagrees with its verification receipt")
    _verify_source(metadata["url"])
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != metadata.get("sha256"):
            raise ValueError(f"{month}: existing archive SHA-256 mismatch")
    return metadata


def _save_month(
    month: str, path: Path, expected_bytes: int | None, columns: list[str] | None,
    timeout: float, attempts: int, reserve_bytes: int, physical_volume: Path | None,
) -> dict:
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".download-") as workdir:
        partial = Path(workdir) / "archive.part"
        started = time.perf_counter()
        url, digest, size = _retry(
            lambda: _download(month, partial, expected_bytes, timeout, reserve_bytes, physical_volume),
            month, attempts,
        )
        download_seconds = time.perf_counter() - started
        downloaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        started = time.perf_counter()
        details = inspect_archive(partial, month)
        if columns is not None and details["columns"] != columns:
            raise ValueError(f"{month}: CSV schema differs from the verified baseline")
        metadata = {
            "metadata_version": METADATA_VERSION,
            "month": month, "status": "verified", "requested_url": archive_url(month), "url": url,
            "filename": path.name, "zip_bytes": size, "sha256": digest, "downloaded_at": downloaded_at,
            "download_seconds": round(download_seconds, 3),
            "validation_seconds": round(time.perf_counter() - started, 3),
            **details,
        }
        # A receipt without a ZIP can be replaced on retry. Visible ZIPs always have a receipt.
        _write_json(path.with_suffix(".json"), metadata)
        partial.replace(path)
        return metadata


def build_manifest(months: list[str], verified: dict[str, dict]) -> dict:
    available = [verified[month] for month in months if month in verified]
    columns = available[0]["columns"] if available else []
    return {
        "metadata_version": METADATA_VERSION, "source": SOURCE, "catalog_url": BASE_URL,
        "period": {"from": months[0], "to": months[-1]},
        "columns": columns, "column_count": len(columns),
        "named_column_count": sum(bool(column) for column in columns),
        "totals": {
            "requested_months": len(months), "verified_months": len(available),
            **{key: sum(item[key] for item in available) for key in ("rows", "zip_bytes", "csv_bytes")},
        },
        "archives": [
            {key: value for key, value in verified[month].items() if key not in {"columns", "metadata_version"}}
            if month in verified else
            {"month": month, "status": "not_verified", "url": archive_url(month)}
            for month in months
        ],
    }


def ingest(
    months: list[str], directory: Path, *, manifest: Path | None = None,
    timeout: float = 30, attempts: int = 3, reserve_bytes: int = DEFAULT_RESERVE_BYTES,
    physical_volume: Path | None = None, plan_only: bool = False, workers: int = 1,
) -> dict:
    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"Expected between 1 and {MAX_WORKERS} workers")
    directory.mkdir(parents=True, exist_ok=True)
    manifest = manifest or directory / "manifest.json"
    if manifest.suffix != ".json" or manifest.name.startswith(ARCHIVE_PREFIX):
        raise ValueError("Manifest must be a JSON file separate from archive receipts")
    paths = {month: directory / archive_url(month).rsplit("/", 1)[-1] for month in months}
    lock = directory / ".ingestion-lock"
    lock.mkdir()
    verified = {}
    columns = None
    try:
        cache_errors = []
        for month, path in paths.items():
            try:
                metadata = _read_cached(month, path)
                if metadata is None:
                    continue
                if columns is not None and metadata["columns"] != columns:
                    raise ValueError(f"{month}: cached CSV schema differs from the baseline")
            except (OSError, ValueError, KeyError) as error:
                cache_errors.append(error)
                LOGGER.error("%s cache verification failed: %s", month, error)
                continue
            columns = metadata["columns"]
            verified[month] = metadata
            LOGGER.info("%s cached, SHA-256 verified", month)
        if not plan_only:
            _write_json(manifest, build_manifest(months, verified))
        if cache_errors:
            raise ValueError(f"Fix the local archives before retrying: {cache_errors[0]}")
        sizes = {month: remote_size(month, timeout, attempts) for month in months if month not in verified}
        estimated_bytes = sum(size if size is not None else UNKNOWN_ZIP_BYTES for size in sizes.values())
        # Concurrent writers can each have a chunk between their disk check and write.
        guarded_reserve = reserve_bytes + (workers - 1) * CHUNK_SIZE
        if sizes:
            for month, size in sizes.items():
                LOGGER.info("%s source ZIP %s B", month, size if size is not None else "unknown")
            LOGGER.info(
                "Planned ZIP downloads: %d B (%d missing lengths), reserve: %d B",
                estimated_bytes, list(sizes.values()).count(None), guarded_reserve,
            )
            require_space(directory, estimated_bytes, guarded_reserve, physical_volume)
        if not plan_only and sizes:
            pending = iter(sizes)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                while batch := list(islice(pending, workers if columns else 1)):
                    jobs = {
                        pool.submit(
                            _save_month, month, paths[month], sizes[month], columns,
                            timeout, attempts, guarded_reserve, physical_volume,
                        ): month
                        for month in batch
                    }
                    failures = []
                    for job in as_completed(jobs):
                        month = jobs[job]
                        try:
                            metadata = job.result()
                        except (OSError, ValueError, BadZipFile, HTTPException) as error:
                            failures.append((month, error))
                            continue
                        columns = metadata["columns"]
                        verified[month] = metadata
                        _write_json(manifest, build_manifest(months, verified))
                        LOGGER.info(
                            "%s verified: ZIP=%d B CSV=%d B rows=%d download=%.3fs validation=%.3fs",
                            month, metadata["zip_bytes"], metadata["csv_bytes"], metadata["rows"],
                            metadata["download_seconds"], metadata["validation_seconds"],
                        )
                    if failures:
                        for month, error in failures:
                            LOGGER.error("%s failed: %s", month, error)
                        raise failures[0][1]
        return build_manifest(months, verified)
    finally:
        lock.rmdir()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, help="first month (YYYY-MM)")
    parser.add_argument("--end", required=True, help="last month (YYYY-MM), inclusive")
    parser.add_argument("--directory", type=Path, default=Path("data/raw/bts"))
    parser.add_argument("--manifest", type=Path, help="defaults to manifest.json in the data directory")
    parser.add_argument("--timeout", type=float, default=30, help="socket timeout in seconds")
    parser.add_argument("--attempts", type=int, default=3, help="maximum attempts per HTTP operation")
    parser.add_argument("--workers", type=int, choices=range(1, MAX_WORKERS + 1), default=1)
    parser.add_argument("--reserve-gib", type=float, default=23, help="minimum free space after downloads")
    parser.add_argument("--physical-volume", type=Path, help="host volume mount for a virtual disk")
    parser.add_argument("--plan-only", action="store_true", help="probe missing ZIPs and check free space")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0 or not 1 <= args.attempts <= 10:
        parser.error("timeout must be positive and attempts must be in [1, 10]")
    if not math.isfinite(args.reserve_gib) or args.reserve_gib < 15:
        parser.error("reserve must be at least 15 GiB")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    started = time.perf_counter()
    try:
        result = ingest(
            month_range(args.start, args.end), args.directory, manifest=args.manifest,
            timeout=args.timeout, attempts=args.attempts, reserve_bytes=math.ceil(args.reserve_gib * GIB),
            physical_volume=args.physical_volume, plan_only=args.plan_only, workers=args.workers,
        )
    except (OSError, ValueError, BadZipFile, HTTPException) as error:
        LOGGER.error("%s", error)
        return 1
    totals = result["totals"]
    LOGGER.info(
        "%s: verified %d/%d months, %d rows, ZIP=%d B, CSV=%d B, elapsed=%.3fs",
        "Plan" if args.plan_only else "Complete", totals["verified_months"], totals["requested_months"],
        totals["rows"], totals["zip_bytes"], totals["csv_bytes"], time.perf_counter() - started,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
