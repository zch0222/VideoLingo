"""Shared helpers for M2 tests (config service, review, artifacts, history)."""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from vl_server import schemas
from vl_server.app import create_app
from vl_server.settings import load_settings

REPO = Path(__file__).resolve().parents[2]
CONTRACTS = Path("/home/yxlm/code/v/docs/contracts/vl-server-v1.openapi.yaml")
AUTH = {"Authorization": "Bearer test-token"}


def make_repo(tmp_path: Path, *, with_terms: bool = True) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO / "config.yaml", repo / "config.yaml")
    if with_terms:
        shutil.copyfile(REPO / "custom_terms.xlsx", repo / "custom_terms.xlsx")
    return repo


def make_app(tmp_path: Path, *, repo_root: Path | None = None, **overrides):
    values: dict[str, Any] = {
        "host": "127.0.0.1",
        "data_dir": tmp_path / "data",
        "repo_root": repo_root if repo_root is not None else REPO,
        "cli_tokens": ("test-token",),
        "env": {},
    }
    values.update(overrides)
    settings = load_settings(**values)
    return create_app(settings=settings)


def make_client(app) -> TestClient:
    return TestClient(app, client=("127.0.0.1", 50000))


def _uuid(n: int) -> str:
    return f"00000000-0000-4000-8000-{n:012d}"


def create_task(
    client: TestClient,
    n: int = 1,
    *,
    config_override: dict[str, Any] | None = None,
    custom_terms_override: list[dict[str, str]] | None = None,
    label: str = "demo",
) -> str:
    payload = {
        "client_instance_id": _uuid(1),
        "client_task_id": _uuid(n),
        "config_override": config_override or {},
        "custom_terms_override": custom_terms_override or [],
        "label": label,
        "request_hash": "0" * 64,
    }
    payload["request_hash"] = schemas.compute_request_hash(
        payload, schemas.CreateTaskRequest
    )
    response = client.post("/api/v1/tasks", json=payload, headers=AUTH)
    assert response.status_code == 201, response.text
    return response.json()["task_id"]


def upload_bytes(
    client: TestClient,
    task_id: str,
    *,
    filename: str,
    kind: str,
    data: bytes,
) -> None:
    upload_id = str(uuid.uuid4())
    init = client.post(
        f"/api/v1/tasks/{task_id}/upload/init",
        json={
            "upload_id": upload_id,
            "filename": filename,
            "kind": kind,
            "total_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "chunk_size": 1024,
        },
        headers=AUTH,
    )
    assert init.status_code == 201, init.text
    put = client.put(
        f"/api/v1/tasks/{task_id}/upload/{upload_id}",
        content=data,
        headers={
            **AUTH,
            "X-Offset": "0",
            "X-Chunk-SHA256": hashlib.sha256(data).hexdigest(),
        },
    )
    assert put.status_code == 200, put.text
    complete = client.post(
        f"/api/v1/tasks/{task_id}/upload/{upload_id}/complete", headers=AUTH
    )
    assert complete.status_code == 200, complete.text


def schema_validator(name: str):
    import warnings

    import jsonschema
    import yaml

    openapi = yaml.safe_load(CONTRACTS.read_text(encoding="utf-8"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        resolver = jsonschema.RefResolver.from_schema(openapi)
    return jsonschema.Draft202012Validator(
        {"$ref": f"#/components/schemas/{name}"}, resolver=resolver
    )


def load_yaml(path: Path) -> dict[str, Any]:
    from ruamel.yaml import YAML

    yaml = YAML()
    data = yaml.load(path.read_text(encoding="utf-8"))
    return json.loads(json.dumps(data, ensure_ascii=False, default=str))
