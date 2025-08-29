import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from datasets import Dataset, Features, Sequence, Value

from .filtering import compute_stats, is_generated_content
from .github import RepoActivity
from .state import RepoRow


@dataclass(slots=True)
class FileEntry:
    repo: str
    path: str
    size: int
    sha1: str
    sha256: str
    language: str | None


def hash_bytes(b: bytes) -> tuple[str, str]:
    return hashlib.sha1(b).hexdigest(), hashlib.sha256(b).hexdigest()


def build_manifest(
    repo_full_name: str, files: Iterable[tuple[str, bytes, str | None]]
) -> list[FileEntry]:
    entries: list[FileEntry] = []
    for path, content, language in files:
        sha1, sha256 = hash_bytes(content)
        entries.append(
            FileEntry(
                repo=repo_full_name,
                path=path,
                size=len(content),
                sha1=sha1,
                sha256=sha256,
                language=language,
            )
        )
    return entries


def save_manifest_jsonl(entries: list[FileEntry], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")


def entries_to_hf_dataset(entries: list[FileEntry]) -> Dataset:
    feats = Features(
        {
            "repo": Value("string"),
            "path": Value("string"),
            "size": Value("int64"),
            "sha1": Value("string"),
            "sha256": Value("string"),
            "language": Value("string"),
        }
    )
    data = [
        {
            "repo": e.repo,
            "path": e.path,
            "size": e.size,
            "sha1": e.sha1,
            "sha256": e.sha256,
            "language": e.language or "",
        }
        for e in entries
    ]
    return Dataset.from_list(data, features=feats)


def load_manifests_to_dataset(manifests_dir: Path) -> Dataset:
    feats = Features(
        {
            "repo": Value("string"),
            "path": Value("string"),
            "size": Value("int64"),
            "sha1": Value("string"),
            "sha256": Value("string"),
            "language": Value("string"),
        }
    )
    # Read all jsonl files and build list
    records = []
    for p in sorted(manifests_dir.glob("*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                records.append(obj)
    return Dataset.from_list(records, features=feats)


def build_hf_repo_record(
    repo: RepoRow,
    files: list[tuple[str, bytes, str | None]],
    gh_meta: RepoActivity | None = None,
) -> dict[str, Any]:
    """Build a single-repo JSON record roughly following the Stack v2 schema.

    Note: blob/content IDs here use simple SHA1/SHA256 of bytes, which may differ from
    Git/SWH identifiers but provide stable content-addressing for updates.
    """
    file_rows: list[dict[str, Any]] = []
    for path, content, language in files:
        text = content.decode("utf-8", errors="replace")
        st = compute_stats(text, path)
        alnum = sum(1 for c in text if c.isalnum())
        alnum_frac = alnum / max(1, len(text))
        is_gen = is_generated_content(text, language)
        sha1, sha256 = hash_bytes(content)
        file_rows.append(
            {
                "blob_id": sha1,
                "path": path,
                "content_id": sha256,
                "language": language or "",
                "length_bytes": st.size,
                "detected_licenses": [],
                "license_type": "",
                "src_encoding": "utf-8",
                "is_vendor": False,
                "is_generated": bool(is_gen),
                "alphanum_fraction": float(alnum_frac),
                "alpha_fraction": float(st.alpha_ratio),
                "num_lines": int(st.nlines),
                "avg_line_length": float(st.avg_line_len),
                "max_line_length": int(st.max_line_len),
            }
        )

    def iso(dt: datetime | None) -> str | None:
        return dt.isoformat() if dt else None

    record = {
        "repo_name": repo.repo_full_name,
        "repo_url": repo.url,
        "snapshot_id": "",  # unknown
        "revision_id": "",  # unknown
        "directory_id": "",  # unknown
        "branch_name": "",  # unknown
        "visit_date": iso(repo.visit_date),
        "revision_date": None,
        "committer_date": None,
        "github_id": (gh_meta.github_id if gh_meta else (repo.github_id or 0)) or 0,
        "star_events_count": (gh_meta.stars if gh_meta else (repo.stars or 0)) or 0,
        "fork_events_count": (gh_meta.forks if gh_meta else 0) or 0,
        "gha_license_id": (gh_meta.license_spdx if gh_meta else "") or "",
        "gha_created_at": iso(gh_meta.created_at) if gh_meta else None,
        "gha_updated_at": iso(gh_meta.updated_at) if gh_meta else iso(repo.updated_at),
        "gha_pushed_at": iso(gh_meta.pushed_at) if gh_meta else iso(repo.pushed_at),
        "gha_language": (gh_meta.primary_language if gh_meta else "") or "",
        "files": file_rows,
        "num_files": len(file_rows),
    }
    return record


def save_hf_repo_record(record: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


def _to_dt(s: Any) -> Any:
    # datasets can handle Python datetime; leave None as is
    if not s:
        return None
    if isinstance(s, datetime):
        return s
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except Exception:
        return None


def load_hf_records_to_dataset(manifests_dir: Path) -> Dataset:
    records: list[dict[str, Any]] = []
    for p in sorted(manifests_dir.glob("*.hf.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        for k in [
            "visit_date",
            "revision_date",
            "committer_date",
            "gha_created_at",
            "gha_updated_at",
            "gha_pushed_at",
        ]:
            obj[k] = _to_dt(obj.get(k))
        # Normalize missing numeric fields
        obj["github_id"] = int(obj.get("github_id") or 0)
        obj["star_events_count"] = int(obj.get("star_events_count") or 0)
        obj["fork_events_count"] = int(obj.get("fork_events_count") or 0)
        # Ensure files list exists
        obj["files"] = obj.get("files") or []
        records.append(obj)
    # Let datasets infer features; datetime objects ensure timestamp types.
    return Dataset.from_list(records)
