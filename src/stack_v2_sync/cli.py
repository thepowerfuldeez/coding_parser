import asyncio
from datetime import UTC, datetime
from pathlib import Path

import typer
from datasets import load_dataset
from rich.console import Console
from rich.table import Table

from .config import Settings
from .github import GitHubClient
from .hf_io import load_repo_index
from .manifest import load_manifests_to_dataset
from .state import State
from .sync import diff_repos_since, fetch_repos

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()


@app.callback()
def main(
    db: Path = typer.Option(Path("state.db"), help="SQLite state path"),
    mirror_dir: Path = typer.Option(Path("mirror"), help="Local mirror dir for tarballs/files"),
    out_dir: Path = typer.Option(Path("out"), help="Output dir for manifests/datasets"),
):
    mirror_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)


@app.command()
def index(
    dataset: str = typer.Option(
        "bigcode/the-stack-v2-train-smol-ids", help="HF dataset repo-index (grouped by repos)"
    ),
    split: str = typer.Option("train", help="HF dataset split"),
    streaming: bool = typer.Option(True, help="Use streaming dataset loading (HF)"),
    limit: int | None = typer.Option(None, help="Limit repos for dry-runs/dev"),
    min_stars: int = typer.Option(1, help="Skip repos with < this many stars"),
    chunks: int = typer.Option(1, help="Total number of shards (for chunking)"),
    chunk: int = typer.Option(0, help="Shard index [0..chunks-1]"),
    db: Path = typer.Option(Path("state.db"), help="SQLite state path"),
):
    """Load the Stack v2 repo-index and seed the local state DB."""
    Settings.from_env()
    state = State(db)
    state.init()
    console.log(f"Loading repo index from {dataset}:{split} (limit={limit}) …")
    repos = load_repo_index(
        dataset,
        split=split,
        limit=limit,
        streaming=streaming,
        min_stars=min_stars,
        chunks=chunks,
        chunk=chunk,
    )
    console.log(f"Seeding {len(repos)} repos into state DB …")
    inserted = state.seed_repos(repos)
    console.log(f"Inserted {inserted} repos (skipped existing). 🎯")


@app.command()
def schema(
    dataset: str = typer.Option(
        "bigcode/the-stack-v2-train-smol-ids", help="HF dataset to inspect"
    ),
    split: str = typer.Option("train", help="Dataset split"),
    streaming: bool = typer.Option(True, help="Use streaming dataset loading (HF)"),
):
    """Print Hugging Face dataset schema (features) for the given dataset/split."""
    ds = load_dataset(dataset, split=split, streaming=streaming)
    console.rule("Dataset Features")
    try:
        console.print(ds.features)
    except Exception:
        console.print("(features unavailable in streaming mode)")
    console.rule("Sample Row")
    try:
        first = next(iter(ds))
        keys = list(first.keys())[:10]
        console.print({k: first.get(k) for k in keys})
    except StopIteration:
        console.print("(empty split)")


@app.command()
def count(
    dataset: str = typer.Option(
        "bigcode/the-stack-v2-train-smol-ids", help="HF dataset repo-index (grouped by repos)"
    ),
    split: str = typer.Option("train", help="HF dataset split"),
    streaming: bool = typer.Option(True, help="Use streaming dataset loading (HF)"),
    min_stars: int = typer.Option(1, help="Skip repos with < this many stars"),
    chunks: int = typer.Option(50, help="Total shards for chunking"),
    limit: int | None = typer.Option(None, help="Limit sample for quicker estimate"),
):
    """Count total repos (after star filter) and per-chunk distribution.

    Uses a stable hash of owner/repo to assign chunk in [0..chunks-1].
    """
    import hashlib
    from datasets import load_dataset

    def pick(fields: dict, *candidates: str) -> str | None:
        for c in candidates:
            if c in fields:
                return fields[c]
        return None

    ds = load_dataset(dataset, split=split, streaming=streaming)
    per = [0 for _ in range(chunks)]
    total = 0
    for i, rec in enumerate(ds):
        if limit is not None and i >= limit:
            break
        url = pick(rec, "repo_url", "url", "homepage", "git_url") or ""
        if not url:
            continue
        if url.startswith("git+"):
            url = url[4:]
        if url.endswith(".git"):
            url = url[:-4]
        if "github.com" not in url:
            continue
        full_name = url.split("github.com/")[-1].strip("/")
        stars = 0
        try:
            stars = int(rec.get("star_events_count"))
        except Exception:
            try:
                stars = int(rec["star_events_count"])  # type: ignore[index]
            except Exception:
                stars = 0
        if stars < min_stars:
            continue
        h = int.from_bytes(hashlib.md5(full_name.encode("utf-8")).digest(), "big") % int(chunks)
        per[h] += 1
        total += 1

    table = Table("chunk", "count")
    for idx, n in enumerate(per):
        table.add_row(str(idx), str(n))
    console.print(table)
    console.log(f"Total (stars >= {min_stars}): {total}; chunks={chunks}; avg per chunk ≈ {total // max(1, chunks)}")


@app.command()
def diff(
    since: str | None = typer.Option(
        None, help="Override repo visit_date; ISO date/time like 2024-04-01"
    ),
    workers: int = typer.Option(16, help="Concurrent GitHub checks"),
    db: Path = typer.Option(Path("state.db"), help="SQLite state path"),
    github_tokens: str | None = typer.Option(
        None, help="Comma-separated GitHub tokens (overrides env GITHUB_TOKENS)"
    ),
):
    """Check GitHub for activity since visit_date (or --since). Updates state."""
    settings = Settings.from_env()
    tokens = (
        [t.strip() for t in github_tokens.split(",") if t.strip()]
        if github_tokens
        else settings.github_tokens
    )
    if not tokens:
        raise typer.BadParameter("Provide --github-tokens or set GITHUB_TOKENS env")
    since_dt = datetime.fromisoformat(since).replace(tzinfo=UTC) if since else None
    state = State(db)
    state.init()
    client = GitHubClient(tokens)

    async def run():
        changed = await diff_repos_since(state, client, workers=workers, since_override=since_dt)
        table = Table("repo", "reason", "pushedAt", "updatedAt", "stars")
        for r in changed[:50]:  # print a sample
            table.add_row(
                r.repo_full_name, r.reason or "?", str(r.pushed_at), str(r.updated_at), str(r.stars)
            )
        console.print(table)
        console.log(f"Total changed repos: {len(changed)} (sample above)")

    asyncio.run(run())


@app.command()
def fetch(
    max_bytes: int = typer.Option(10 * 1024 * 1024, help="Skip files > this size (10MB)"),
    workers: int = typer.Option(8, help="Downloader workers"),
    languages: str | None = typer.Option(
        None,
        help=("Comma-separated allowlist of languages (default 39 Stack-v2 languages)."),
    ),
    respect_optouts: bool = typer.Option(True, help="Skip known opt-out repos"),
    ty_analysis: bool = typer.Option(
        True, help="Run Astral ty analysis for Python files; write report"
    ),
    hf_like: bool = typer.Option(
        False, help="Also emit HF-style per-repo JSON with file summaries"
    ),
    mirror_dir: Path = typer.Option(Path("mirror"), help="Local mirror dir for tarballs/files"),
    out_dir: Path = typer.Option(Path("out"), help="Output dir for manifests/datasets"),
    db: Path = typer.Option(Path("state.db"), help="SQLite state path"),
    github_tokens: str | None = typer.Option(
        None, help="Comma-separated GitHub tokens (overrides env GITHUB_TOKENS)"
    ),
):
    """Optionally fetch tarballs for changed repos, materialize, filter, and emit manifests."""
    settings = Settings.from_env()
    tokens = (
        [t.strip() for t in github_tokens.split(",") if t.strip()]
        if github_tokens
        else settings.github_tokens
    )
    if not tokens:
        raise typer.BadParameter("Provide --github-tokens or set GITHUB_TOKENS env")
    state = State(db)
    state.init()
    client = GitHubClient(tokens)

    async def run():
        await fetch_repos(
            state=state,
            gh=client,
            out_dir=out_dir,
            mirror_dir=mirror_dir,
            max_file_bytes=max_bytes,
            languages=[s.strip() for s in languages.split(",")] if languages else None,
            workers=workers,
            respect_optouts=respect_optouts,
            ty_analysis=ty_analysis,
            hf_like=hf_like,
        )

    asyncio.run(run())


@app.command()
def build(
    out_dir: Path = typer.Option(Path("out"), help="Output dir with manifests (*.jsonl)"),
    save_to: Path | None = typer.Option(None, help="Local path to save dataset (save_to_disk)"),
    push_to: str | None = typer.Option(None, help="HF repo id to push (e.g. user/repo)"),
    private: bool = typer.Option(False, help="Push as private dataset"),
):
    """Build a Hugging Face Dataset from manifests and optionally push to the Hub."""
    ds = load_manifests_to_dataset(out_dir)
    if save_to:
        ds.save_to_disk(str(save_to))
    if push_to:
        # Requires HF auth via env (HF_TOKEN) or `huggingface-cli login`
        ds.push_to_hub(push_to, private=private)


if __name__ == "__main__":
    app()


@app.command()
def status(db: Path = typer.Option(Path("state.db"), help="SQLite state path")):
    """Print a summary of repo statuses and totals."""

    from .state import State

    state = State(db)
    state.init()
    con = state._connect()
    cur = con.cursor()
    table = Table("status", "count")
    total = 0
    for row in cur.execute(
        "SELECT status, COUNT(*) as n FROM repos GROUP BY status ORDER BY n DESC"
    ):
        table.add_row(str(row["status"] or "(null)"), str(row["n"]))
        total += int(row["n"])
    console.print(table)
    console.log(f"Total repos tracked: {total}")


@app.command()
def sync_chunk(
    dataset: str = typer.Option(
        "bigcode/the-stack-v2-train-smol-ids", help="HF dataset repo-index"
    ),
    split: str = typer.Option("train", help="HF dataset split"),
    streaming: bool = typer.Option(True, help="Use streaming dataset loading (HF)"),
    min_stars: int = typer.Option(1, help="Skip repos with < this many stars"),
    chunks: int = typer.Option(50, help="Total shards for chunking"),
    chunk: int = typer.Option(0, help="This shard index [0..chunks-1]"),
    diff_workers: int = typer.Option(64, help="Concurrent GitHub checks"),
    fetch_workers: int = typer.Option(64, help="Downloader workers"),
    ty_analysis: bool = typer.Option(False, help="Run ty checks for Python files"),
    out_base: Path = typer.Option(Path("out"), help="Base out dir (per-chunk subdirs created)"),
    mirror_base: Path = typer.Option(Path("mirror"), help="Base mirror dir (per-chunk)"),
    db: Path = typer.Option(Path("state.db"), help="SQLite state path"),
    github_tokens: str | None = typer.Option(None, help="Comma-separated GitHub tokens"),
    push_to: str | None = typer.Option(None, help="HF dataset repo to push (user/private)"),
    private: bool = typer.Option(True, help="Push dataset as private"),
    limit: int | None = typer.Option(None, help="Limit repos seeded from HF (for smoke tests)"),
):
    """End-to-end pipeline for a single chunk: index -> diff -> fetch -> build -> optional push.

    Uses a stable hash over repo name to assign repos to chunks. Resumable via the SQLite state.
    """
    settings = Settings.from_env()
    tokens = (
        [t.strip() for t in github_tokens.split(",") if t.strip()]
        if github_tokens
        else settings.github_tokens
    )
    if not tokens:
        raise typer.BadParameter("Provide --github-tokens or set GITHUB_TOKENS env")

    # Paths for this shard
    out_dir = out_base / f"chunk-{chunk:02d}"
    mirror_dir = mirror_base / f"chunk-{chunk:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    mirror_dir.mkdir(parents=True, exist_ok=True)

    state = State(db)
    state.init()
    console.rule(f"Index chunk {chunk}/{chunks - 1}")
    repos = load_repo_index(
        dataset,
        split=split,
        limit=limit,
        streaming=streaming,
        min_stars=min_stars,
        chunks=chunks,
        chunk=chunk,
    )
    inserted = state.seed_repos(repos)
    console.log(f"Inserted {inserted} repos for this chunk (skipped existing)")

    client = GitHubClient(tokens)

    async def run():
        console.rule("Diff")
        changed = await diff_repos_since(state, client, workers=diff_workers, since_override=None)
        console.log(f"Changed repos in chunk: {len(changed)}")
        console.rule("Fetch")
        await fetch_repos(
            state=state,
            gh=client,
            out_dir=out_dir,
            mirror_dir=mirror_dir,
            max_file_bytes=10 * 1024 * 1024,
            languages=None,
            respect_optouts=True,
            workers=fetch_workers,
            ty_analysis=ty_analysis,
            hf_like=True,
        )
        console.rule("Build (HF-style)")
        from .manifest import load_hf_records_to_dataset

        ds = load_hf_records_to_dataset(out_dir)
        if push_to:
            ds.push_to_hub(push_to, private=private)

    asyncio.run(run())
