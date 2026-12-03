import base64
import hashlib
import json
import os
import time
from pathlib import Path
from urllib.parse import quote

import requests


# SOMA-1 GitHub Inspector V2 — read-only + disk cache.
# Fixed scope: kislay-prasad/GEPER.

GITHUB_API = "https://api.github.com"
GITHUB_OWNER = "kislay-prasad"
GITHUB_REPO = "GEPER"
TIMEOUT = 25
MAX_FILE_SIZE = 1_000_000
MAX_TREE_ITEMS = 250
CACHE_TTL_SECONDS = 24 * 60 * 60

CACHE_DIR = Path(__file__).resolve().parent / ".soma_github_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "SOMA-1-GitHub-Inspector",
}

# Optional read-only token raises the GitHub API rate limit.
if os.getenv("GITHUB_TOKEN"):
    HEADERS["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"


def _cache_path(endpoint, params):
    key_data = json.dumps(
        {"endpoint": endpoint, "params": params or {}}, sort_keys=True
    ).encode("utf-8")
    key = hashlib.sha256(key_data).hexdigest()
    return CACHE_DIR / f"{key}.json"


def _read_cache(path):
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        return record if "payload" in record else None
    except (OSError, json.JSONDecodeError):
        return None


def github_request(endpoint, params=None, force_refresh=False):
    """GET-only GitHub API request with a 24-hour disk cache."""
    cache_file = _cache_path(endpoint, params)
    cached = _read_cache(cache_file)
    now = time.time()

    if cached and not force_refresh:
        age = max(0, now - float(cached.get("fetched_at", 0)))
        if age <= CACHE_TTL_SECONDS:
            return cached["payload"]

    try:
        response = requests.get(
            f"{GITHUB_API}{endpoint}",
            headers=HEADERS,
            params=params,
            timeout=TIMEOUT,
        )
        if response.status_code == 404:
            return {"error": "GitHub resource not found.", "status_code": 404}
        if response.status_code in (403, 429):
            if cached:
                return cached["payload"]
            return {
                "error": "GitHub API rate limit or access restriction; no cached copy is available.",
                "status_code": response.status_code,
            }
        response.raise_for_status()
        payload = response.json()
        cache_file.write_text(
            json.dumps(
                {"fetched_at": now, "payload": payload}, ensure_ascii=False
            ),
            encoding="utf-8",
        )
        return payload
    except requests.exceptions.Timeout:
        if cached:
            return cached["payload"]
        return {"error": "GitHub request timed out; no cached copy is available."}
    except requests.exceptions.RequestException as error:
        if cached:
            return cached["payload"]
        return {"error": f"GitHub request failed: {error}"}
    except ValueError:
        if cached:
            return cached["payload"]
        return {"error": "GitHub returned an invalid JSON response."}


def inspect_repo():
    data = github_request(f"/repos/{GITHUB_OWNER}/{GITHUB_REPO}")
    if "error" in data:
        return data
    return {
        "repository": data.get("full_name"),
        "description": data.get("description"),
        "default_branch": data.get("default_branch"),
        "visibility": data.get("visibility"),
        "stars": data.get("stargazers_count"),
        "last_updated": data.get("updated_at"),
        "html_url": data.get("html_url"),
    }


def inspect_tree(path=""):
    repo_data = github_request(f"/repos/{GITHUB_OWNER}/{GITHUB_REPO}")
    if "error" in repo_data:
        return repo_data
    branch = repo_data.get("default_branch")
    if not branch:
        return {"error": "Default branch could not be determined."}
    endpoint = (
        f"/repos/{GITHUB_OWNER}/{GITHUB_REPO}/git/trees/"
        f"{quote(branch, safe='')}"
    )
    data = github_request(endpoint, params={"recursive": "1"})
    if "error" in data:
        return data
    items = data.get("tree", [])
    if path:
        prefix = path.strip("/") + "/"
        items = [item for item in items if item.get("path", "").startswith(prefix)]
    return {
        "repository": f"{GITHUB_OWNER}/{GITHUB_REPO}",
        "default_branch": branch,
        "path_filter": path or "/",
        "truncated": data.get("truncated", False),
        "total_items_matching_filter": len(items),
        "items": [
            {"path": item.get("path"), "type": item.get("type"), "size": item.get("size")}
            for item in items[:MAX_TREE_ITEMS]
        ],
    }


def read_repo_file(path):
    if not isinstance(path, str) or not path.strip():
        return {"error": "A repository-relative file path is required."}
    clean_path = path.strip().strip("/")
    if clean_path.startswith(".") and clean_path in (".", ".."):
        return {"error": "Invalid repository file path."}
    if ".." in clean_path.split("/"):
        return {"error": "Invalid repository file path."}
    endpoint = (
        f"/repos/{GITHUB_OWNER}/{GITHUB_REPO}/contents/"
        f"{quote(clean_path, safe='/')}"
    )
    data = github_request(endpoint)
    if "error" in data:
        return data
    if data.get("type") != "file":
        return {"error": "Requested path is not a file."}
    size = data.get("size", 0)
    if size > MAX_FILE_SIZE:
        return {
            "error": "File exceeds the inspector's 1 MB Contents API limit.",
            "file_size": size,
            "maximum_allowed": MAX_FILE_SIZE,
            "path": clean_path,
        }
    if data.get("encoding") != "base64" or not data.get("content"):
        return {
            "error": "GitHub did not return base64 file content.",
            "path": clean_path,
        }
    try:
        raw = base64.b64decode(data["content"], validate=False)
        content = raw.decode("utf-8", errors="replace")
    except (ValueError, UnicodeError) as error:
        return {"error": f"Could not decode repository file: {error}"}
    return {
        "repository": f"{GITHUB_OWNER}/{GITHUB_REPO}",
        "path": clean_path,
        "size": size,
        "content": content,
        "truncated": False,
        "line_count": len(content.splitlines()),
        "html_url": data.get("html_url"),
        "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def inspect_commits(limit=10):
    try:
        limit = max(1, min(int(limit), 30))
    except (TypeError, ValueError):
        limit = 10
    data = github_request(
        f"/repos/{GITHUB_OWNER}/{GITHUB_REPO}/commits",
        params={"per_page": limit},
    )
    if isinstance(data, dict) and "error" in data:
        return data
    return {
        "repository": f"{GITHUB_OWNER}/{GITHUB_REPO}",
        "commits": [
            {
                "sha": item.get("sha"),
                "message": item.get("commit", {}).get("message", ""),
                "author": item.get("commit", {}).get("author", {}).get("name"),
                "date": item.get("commit", {}).get("author", {}).get("date"),
            }
            for item in data
        ],
    }


def inspect_workflow_runs(limit=10):
    try:
        limit = max(1, min(int(limit), 30))
    except (TypeError, ValueError):
        limit = 10
    data = github_request(
        f"/repos/{GITHUB_OWNER}/{GITHUB_REPO}/actions/runs",
        params={"per_page": limit},
    )
    if "error" in data:
        return data
    return {
        "repository": f"{GITHUB_OWNER}/{GITHUB_REPO}",
        "total_count": data.get("total_count"),
        "workflow_runs": [
            {
                "name": item.get("name"),
                "status": item.get("status"),
                "conclusion": item.get("conclusion"),
                "branch": item.get("head_branch"),
                "created_at": item.get("created_at"),
                "html_url": item.get("html_url"),
            }
            for item in data.get("workflow_runs", [])
        ],
    }


def github_inspect(operation, path="", limit=10):
    if operation == "repo":
        return inspect_repo()
    if operation == "tree":
        return inspect_tree(path)
    if operation == "file":
        return read_repo_file(path)
    if operation == "commits":
        return inspect_commits(limit)
    if operation == "workflow_runs":
        return inspect_workflow_runs(limit)
    return {
        "error": "Unsupported GitHub operation.",
        "allowed_operations": ["repo", "tree", "file", "commits", "workflow_runs"],
    }
