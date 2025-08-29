import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime

from datasets import load_dataset

from .state import RepoRow


@dataclass(slots=True)
class RepoIndexRow:
    repo_full_name: str
    url: str
    host: str
    visit_date: datetime | None


def _parse_visit_date(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        # Many HF datasets store ISO8601; normalize to aware UTC
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if not dt.tzinfo:
            dt = dt.replace(tzinfo=UTC)
        return dt
    except Exception:
        return None


def load_repo_index(
    dataset: str,
    *,
    split: str = "train",
    limit: int | None = None,
    streaming: bool = True,
    min_stars: int = 0,
    chunks: int = 1,
    chunk: int = 0,
) -> list[RepoRow]:
    ds = load_dataset(dataset, split=split, streaming=streaming)
    rows: list[RepoRow] = []
    count = 0

    # Try to be flexible with field names
    def pick(fields: dict, *candidates: str) -> str | None:
        for c in candidates:
            if c in fields:
                return fields[c]
        return None

    for rec in ds:
        if limit is not None and count >= limit:
            break
        url = pick(rec, "repo_url", "url", "homepage", "git_url") or ""
        if not url:
            continue
        # Normalize
        if url.startswith("git+"):
            url = url[4:]
        if url.endswith(".git"):
            url = url[:-4]
        host = "github.com" if "github.com" in url else "unknown"
        # full name: owner/repo
        full_name = url.split("github.com/")[-1].strip("/")
        visit_date = _parse_visit_date(pick(rec, "visit_date", "visited_at", "snapshot_date"))
        # star filter (prefer HF field if present)
        try:
            stars = (
                int(rec.get("star_events_count"))
                if isinstance(rec, dict)
                else int(rec["star_events_count"])
            )  # type: ignore[index]
        except Exception:
            stars = 0
        if stars < min_stars:
            continue
        # sharding (stable hash on repo name)
        if chunks > 1:
            h = int.from_bytes(hashlib.md5(full_name.encode("utf-8")).digest(), "big") % int(chunks)
            if h != int(chunk):
                continue
        rows.append(
            RepoRow(
                repo_full_name=full_name,
                host=host,
                url=url,
                visit_date=visit_date,
            )
        )
        count += 1
    return rows
