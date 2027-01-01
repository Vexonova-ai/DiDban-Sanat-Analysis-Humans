"""Exercise session discovery, person queries, and artifact boundaries over HTTP."""

import json
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZipFile

import cv2
import numpy as np
import pytest

from src.pipeline.dashboard import JobManager
from tests.fixtures.dashboard_http import credentials, request, serve_dashboard
from tests.fixtures.explorer_sessions import LEGACY, MODERN, OBSERVATION, seed_sessions, write_json

ROOT = "/api/explorer/sessions"


@pytest.fixture
def explorer(tmp_path):
    seed_sessions(tmp_path)
    with serve_dashboard(JobManager(tmp_path, object())) as server:
        yield server, credentials(server), tmp_path


def _get(server, headers, path):
    code, _, data = request(server, "GET", path, headers=headers)
    assert code == 200
    return json.loads(data)


def _person(key=MODERN, pid=7):
    return f"{ROOT}/{key}/persons/{pid}"


def _file(key, pid, path, *, thumbnail=0):
    return _person(key, pid) + "/file?" + urlencode({"path": path, "thumbnail": thumbnail})


def test_saved_sessions_search_and_details(explorer):
    server, headers, _ = explorer
    assert request(server, "GET", ROOT)[0] == 403
    assert request(server, "GET", "/person_explorer.js", headers=headers)[0] == 200
    page = _get(server, headers, ROOT)
    assert {row["id"] for row in page["sessions"]} == {MODERN, LEGACY}
    persons = _get(server, headers, f"{ROOT}/{MODERN}/persons")
    assert persons["persons"] == [7, 8] and persons["categories"] == ["Hair", "Upper-clothes"]
    assert _get(server, headers, f"{ROOT}/{MODERN}/persons?q=7&category=Hair")["persons"] == [7]
    assert _get(server, headers, f"{ROOT}/{MODERN}/persons?q=8&category=Hair")["persons"] == []
    detail = _get(server, headers, _person())
    assert detail["source"]["frame_id"] == 4 and detail["source"]["confirmation_frame_id"] == 19
    assert detail["source"]["timestamp"] == 0.16 and detail["session_id"] == "saved-session"
    assert detail["attributes"]["Upper-clothes_color"] == "green"
    assert {item["kind"] for item in detail["files"] if item["available"]} == {
        "source",
        "overlay",
        "parsing",
        "metadata",
        "mask",
        "part",
    }
    (missing,) = [item for item in detail["files"] if not item["available"]]
    assert missing["label"] == "Hair"
    assert _get(server, headers, _person(pid=8))["files"] == []
    legacy = _get(server, headers, _person(LEGACY, 2))
    assert {file["kind"] for file in legacy["files"]} == {"source", "mask"}
    assert legacy["source"] == {"frame_id": 0} and legacy["session_id"] is None


def test_optional_cards_project_recorded_fields_and_selected_frame(explorer):
    server, headers, root = explorer
    write_json(
        root / MODERN / "report.json",
        {
            "state": "completed",
            "source_kind": "stream",
            "analyzed": 1,
            "elapsed_seconds": 3.25,
            "source_url": "private source URL",
        },
    )
    page = _get(server, headers, ROOT + "?cards=1")
    modern = next(row for row in page["sessions"] if row["id"] == MODERN)
    assert modern == {
        "id": MODERN,
        "state": "saved",
        "status": "completed",
        "source_kind": "stream",
        "analyzed": 1,
        "elapsed": 3.25,
        "saved_at": modern["saved_at"],
    }
    assert "source_kind" not in next(row for row in page["sessions"] if row["id"] == LEGACY)
    assert "status" not in _get(server, headers, ROOT)["sessions"][0]
    page = _get(server, headers, f"{ROOT}/{MODERN}/persons?cards=1")
    analyzed, observed = page["cards"]
    assert analyzed["person_id"] == 7 and analyzed["analysis"] == "analyzed"
    assert analyzed["thumbnail"]["path"] == f"{OBSERVATION}/person.jpg"
    assert analyzed["source"] == {"frame_id": 4, "timestamp": 0.16}
    assert observed["person_id"] == 8 and observed["analysis"] == "observed"
    assert observed["thumbnail"] is None
    assert "cards" not in _get(server, headers, f"{ROOT}/{MODERN}/persons")


def test_person_files_thumbnails_and_zip_are_scoped(explorer):
    server, headers, root = explorer
    extra = root / MODERN / OBSERVATION / "parts/not-declared.png"
    extra.write_bytes(b"not in manifest")
    original = _file(MODERN, 7, f"{OBSERVATION}/person.jpg")
    code, fields, body = request(server, "GET", original, headers=headers)
    assert code == 200 and fields["Content-Type"] == "image/jpeg"
    assert cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_UNCHANGED).shape[:2] == (540, 360)
    thumb = _file(MODERN, 7, f"{OBSERVATION}/person.jpg", thumbnail=1)
    code, fields, body = request(server, "GET", thumb, headers=headers)
    assert code == 200 and fields["Content-Type"] == "image/png"
    assert max(cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_UNCHANGED).shape[:2]) == 320
    parsing = _file(MODERN, 7, f"{OBSERVATION}/parsing.png", thumbnail=1)
    code, _, body = request(server, "GET", parsing, headers=headers)
    assert code == 200
    assert set(np.unique(cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_UNCHANGED))) == {
        0,
        1,
    }
    for key, pid, path in (
        (MODERN, 8, f"{OBSERVATION}/person.jpg"),
        (LEGACY, 2, f"{OBSERVATION}/person.jpg"),
        (MODERN, 7, f"../{LEGACY}/person-2-source.jpg"),
        (MODERN, 7, r"..\person-2-source.jpg"),
        (MODERN, 7, "persons.json"),
        (MODERN, 7, f"{OBSERVATION}/masks/hair.png"),
        (MODERN, 7, f"{OBSERVATION}/parts/not-declared.png"),
    ):
        assert request(server, "GET", _file(key, pid, path), headers=headers)[0] == 404
    code, fields, body = request(server, "GET", _person() + "/zip", headers=headers)
    assert code == 200 and 'filename="person-7.zip"' in fields["Content-Disposition"]
    with ZipFile(BytesIO(body)) as archive:
        assert set(archive.namelist()) == {
            item["path"] for item in _get(server, headers, _person())["files"] if item["available"]
        }
        assert archive.testzip() is None
    assert request(server, "GET", _person(pid=8) + "/zip", headers=headers)[0] == 404


def test_symlink_pointing_at_other_session_is_unavailable(explorer):
    server, headers, root = explorer
    relative = f"{OBSERVATION}/person.jpg"
    image = root / MODERN / relative
    image.unlink()
    try:
        image.symlink_to(root / LEGACY / "person-2-source.jpg")
    except OSError:
        pytest.skip("This host does not permit creating file symlinks.")
    assert request(server, "GET", _file(MODERN, 7, relative), headers=headers)[0] == 404
    assert not next(
        item for item in _get(server, headers, _person())["files"] if item["path"] == relative
    )["available"]
    code, _, body = request(server, "GET", _person() + "/zip", headers=headers)
    assert code == 200
    with ZipFile(BytesIO(body)) as archive:
        assert relative not in archive.namelist()


def test_session_and_person_paging_and_active_deltas_do_not_rescan(explorer, monkeypatch):
    server, headers, root = explorer
    original = Path.iterdir
    scans = []

    def iterdir(path):
        if path == root:
            scans.append(path)
        return original(path)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    for index in range(26):
        key = f"{index:032x}"
        write_json(
            root / key / "persons.json", {"persons": [{"person_id": pid} for pid in range(30)]}
        )
    assert len(_get(server, headers, ROOT)["sessions"]) == 25
    assert len(_get(server, headers, ROOT + "?offset=25")["sessions"]) == 3
    key = f"{0:032x}"
    assert _get(server, headers, f"{ROOT}/{key}/persons?offset=25")["persons"] == list(
        range(25, 30)
    )
    cards = _get(server, headers, f"{ROOT}/{key}/persons?offset=25&cards=1")["cards"]
    assert [card["person_id"] for card in cards] == list(range(25, 30))
    running = "c" * 32
    manager = server.manager
    with manager.lock:
        manager.jobs[running] = {"state": "running", "gallery": [{"person_id": 12}]}
    assert _get(server, headers, ROOT)["sessions"][0]["id"] == running
    assert _get(server, headers, f"{ROOT}/{running}/persons")["persons"] == [12]
    with manager.lock:
        manager.jobs[running]["gallery"] = [
            {"person_id": 12},
            {"person_id": 13, "labels": ["pants"]},
        ]
    assert _get(server, headers, f"{ROOT}/{running}/persons?category=pants")["persons"] == [13]
    assert scans == [root]


def test_corrupt_manifest_returns_an_error_without_breaking_other_sessions(explorer):
    server, headers, root = explorer
    (root / MODERN / "persons.json").write_text("{broken", encoding="utf-8")
    assert request(server, "GET", f"{ROOT}/{MODERN}/persons", headers=headers)[0] == 422
    assert _get(server, headers, f"{ROOT}/{LEGACY}/persons")["persons"] == [2]
