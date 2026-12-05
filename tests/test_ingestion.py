import csv
import hashlib
import io
import json
import stat
from types import SimpleNamespace
from urllib.error import HTTPError
from zipfile import BadZipFile, ZipFile, ZipInfo

import pytest

from flight_predict import ingestion
from flight_predict.bts_validation import REQUIRED_FIELDS, inspect_archive

MONTH = "2023-01"
ARCHIVE = f"{ingestion.ARCHIVE_PREFIX}_2023_1.zip"


def _archive_bytes(*, date_fields=("2023", "1", "1", "7", "2023-01-01"), target="1.00"):
    csv_text = io.StringIO(newline="")
    writer = csv.writer(csv_text)
    writer.writerow([*REQUIRED_FIELDS, ""])
    writer.writerow([*date_fields, "AA", "A\nBC", "DEF", "0950", "1210", "140", "702",
                     "15.00", target, "0.00", "0.00", ""])
    writer.writerow([*date_fields, "AA", "ABC", "DEF", "1030", "1230", "120", "702",
                     "", "", "1.00", "0.00", ""])
    archive = io.BytesIO()
    with ZipFile(archive, "w") as stream:
        stream.writestr("flights.csv", csv_text.getvalue())
        stream.writestr("readme.html", "definitions")
    return archive.getvalue()


class Response(io.BytesIO):
    def __init__(self, content=b"", *, length=None, status=200, headers=None, month=MONTH):
        super().__init__(content)
        self.headers = headers or {}
        if length is not None:
            self.headers["Content-Length"] = str(length)
        self.status = status
        self.month = month

    def geturl(self):
        return ingestion.archive_url(self.month)


def test_month_range_and_archive_url():
    assert ingestion.month_range("2023-11", "2024-02") == ["2023-11", "2023-12", "2024-01", "2024-02"]
    assert len(ingestion.month_range("2023-01", "2024-12")) == 24
    assert ingestion.archive_url(MONTH) == (
        "https://transtats.bts.gov/PREZIP/"
        "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2023_1.zip"
    )
    with pytest.raises(ValueError):
        ingestion.month_range("2024-01", "2023-01")
    with pytest.raises(ValueError):
        ingestion.month_range("2023-13", "2024-01")


def test_http_404_is_not_retried(monkeypatch, tmp_path):
    calls = []

    def open_request(request, *, timeout):
        calls.append((request.get_method(), timeout))
        raise HTTPError(request.full_url, 404, "Not found", {}, None)

    monkeypatch.setattr(ingestion, "urlopen", open_request)
    with pytest.raises(HTTPError, match="404"):
        ingestion.ingest([MONTH], tmp_path, timeout=7, reserve_bytes=0)

    assert calls == [("HEAD", 7)]
    assert not (tmp_path / ARCHIVE).exists()
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["archives"][0]["status"] == "not_verified"


def test_remote_size_falls_back_to_partial_get(monkeypatch):
    def open_request(request, *, timeout):
        if request.get_method() == "HEAD":
            raise HTTPError(request.full_url, 405, "Method not allowed", {}, None)
        assert request.get_header("Range") == "bytes=0-0"
        return Response(b"p", status=206, length=1, headers={"Content-Range": "bytes 0-0/1234"})

    monkeypatch.setattr(ingestion, "urlopen", open_request)
    assert ingestion.remote_size(MONTH, 1, 1) == 1234


def test_ingestion_retries_then_reuses_verified_archive(monkeypatch, tmp_path):
    raw = _archive_bytes()
    calls = []
    sleeps = []

    def open_request(request, *, timeout):
        if isinstance(request, str):
            calls.append("GET")
            if calls.count("GET") == 1:
                raise HTTPError(request, 503, "Unavailable", {}, None)
            return Response(raw, length=len(raw))
        calls.append(request.get_method())
        return Response(length=len(raw))

    monkeypatch.setattr(ingestion, "urlopen", open_request)
    monkeypatch.setattr(ingestion, "time", SimpleNamespace(sleep=sleeps.append, perf_counter=ingestion.time.perf_counter))
    result = ingestion.ingest([MONTH], tmp_path, reserve_bytes=0)
    assert calls == ["HEAD", "GET", "GET"]
    assert sleeps == [1]
    assert (tmp_path / ARCHIVE).read_bytes() == raw
    assert result == json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    item = result["archives"][0]
    assert result["period"] == {"from": MONTH, "to": MONTH}
    assert result["columns"] == [*REQUIRED_FIELDS, ""]
    assert result["named_column_count"] == len(REQUIRED_FIELDS)
    assert result["totals"] == {
        "requested_months": 1, "verified_months": 1, "rows": 2,
        "zip_bytes": len(raw), "csv_bytes": item["csv_bytes"],
    }
    assert item["sha256"] == hashlib.sha256(raw).hexdigest()
    assert item["first_flight_date"] == item["last_flight_date"] == "2023-01-01"
    assert item["target_positive_rows"] == item["target_missing_rows"] == 1
    assert item["status"] == "verified"

    assert ingestion.ingest([MONTH], tmp_path, reserve_bytes=0) == result
    assert calls == ["HEAD", "GET", "GET"]

    (tmp_path / ARCHIVE).write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ingestion.ingest([MONTH], tmp_path, reserve_bytes=0)
    assert calls == ["HEAD", "GET", "GET"]
    stale = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert stale["archives"][0]["status"] == "not_verified"


def test_bad_zip_does_not_publish_archive(monkeypatch, tmp_path):
    content = b"not a zip"
    monkeypatch.setattr(ingestion, "urlopen", lambda *args, **kwargs: Response(content, length=len(content)))
    with pytest.raises(BadZipFile):
        ingestion.ingest([MONTH], tmp_path, reserve_bytes=0)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["manifest.json"]


def test_short_response_is_retried_without_publishing_partial_file(monkeypatch, tmp_path):
    raw = _archive_bytes()
    responses = iter([Response(raw[:20], length=len(raw)), Response(raw, length=len(raw))])

    def open_request(request, *, timeout):
        if isinstance(request, str):
            assert not (tmp_path / ARCHIVE).exists()
            return next(responses)
        return Response(length=len(raw))

    monkeypatch.setattr(ingestion, "urlopen", open_request)
    monkeypatch.setattr(ingestion.time, "sleep", lambda delay: None)
    ingestion.ingest([MONTH], tmp_path, reserve_bytes=0)
    assert (tmp_path / ARCHIVE).read_bytes() == raw
    assert not list(tmp_path.glob(".download-*"))


def test_parallel_batch_preserves_verified_months_when_one_archive_fails(monkeypatch, tmp_path):
    months = ingestion.month_range("2023-01", "2023-04")
    contents = {
        MONTH: _archive_bytes(),
        "2023-02": _archive_bytes(date_fields=("2023", "2", "1", "3", "2023-02-01")),
        "2023-03": b"not a zip",
        "2023-04": _archive_bytes(date_fields=("2023", "4", "1", "6", "2023-04-01")),
    }

    def open_request(request, *, timeout):
        if isinstance(request, str):
            month = next(month for month in months if request == ingestion.archive_url(month))
            return Response(contents[month], length=len(contents[month]), month=month)
        month = next(month for month in months if request.full_url == ingestion.archive_url(month))
        return Response(length=len(contents[month]), month=month)

    monkeypatch.setattr(ingestion, "urlopen", open_request)
    with pytest.raises(BadZipFile):
        ingestion.ingest(months, tmp_path, workers=2, reserve_bytes=0)
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert [item["status"] for item in manifest["archives"]] == [
        "verified", "verified", "not_verified", "not_verified",
    ]
    assert manifest["totals"]["verified_months"] == 2
    assert len(list(tmp_path.glob("*.zip"))) == 2


def test_zip_crc_is_checked(tmp_path):
    damaged = _archive_bytes().replace(b"definitions", b"XXXXnitions", 1)
    path = tmp_path / "damaged.zip"
    path.write_bytes(damaged)
    with pytest.raises(BadZipFile, match="CRC"):
        inspect_archive(path, MONTH)


@pytest.mark.parametrize("filename", ["../outside.txt", "/absolute.csv", "x\\outside.csv", "C:outside.csv", "NUL.csv"])
def test_unsafe_zip_member_is_rejected(tmp_path, filename):
    path = tmp_path / "unsafe.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr(filename, "content")
    with pytest.raises(ValueError, match="Unsafe ZIP member"):
        inspect_archive(path, MONTH)
    assert list(tmp_path.iterdir()) == [path]


def test_zip_symlink_is_rejected(tmp_path):
    path = tmp_path / "unsafe.zip"
    member = ZipInfo("flights.csv")
    member.create_system = 3
    member.external_attr = (stat.S_IFLNK | 0o777) << 16
    with ZipFile(path, "w") as archive:
        archive.writestr(member, "target.csv")
    with pytest.raises(ValueError, match="Unsafe ZIP member"):
        inspect_archive(path, MONTH)


def test_disk_guard_checks_physical_volume(monkeypatch, tmp_path):
    physical = tmp_path / "physical"
    monkeypatch.setattr(
        ingestion.shutil, "disk_usage", lambda path: SimpleNamespace(free=100 if path == physical else 200),
    )
    with pytest.raises(ValueError, match="missing=1 B"):
        ingestion.require_space(tmp_path, incoming_bytes=25, reserve_bytes=76, physical_volume=physical)
    assert ingestion.require_space(tmp_path, 25, 75, physical_volume=physical) == 100


@pytest.mark.parametrize(
    ("date_fields", "target", "message"),
    [
        (("2023", "2", "1", "3", "2023-02-01"), "1", "outside 2023-01"),
        (("2023", "1", "2", "7", "2023-01-01"), "1", "calendar fields disagree"),
        (("2023", "1", "1", "7", "2023-01-01"), "0", "ArrDel15 disagrees"),
    ],
)
def test_inconsistent_rows_are_rejected(tmp_path, date_fields, target, message):
    path = tmp_path / "invalid.zip"
    path.write_bytes(_archive_bytes(date_fields=date_fields, target=target))
    with pytest.raises(ValueError, match=message):
        inspect_archive(path, MONTH)
