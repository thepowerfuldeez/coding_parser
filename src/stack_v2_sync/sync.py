import asyncio
import io
import tarfile
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .filtering import detect_language, should_keep_file
from .github import GitHubClient
from .state import RepoRow, State

SIX_YEARS = timedelta(days=6 * 365)


@dataclass(slots=True)
class ChangeRow:
    repo_full_name: str
    pushed_at: datetime | None
    updated_at: datetime | None
    stars: int | None
    reason: str | None


async def diff_repos_since(
    state: State,
    gh: GitHubClient,
    *,
    workers: int = 16,
    since_override: datetime | None = None,
) -> list[ChangeRow]:
    changed: list[ChangeRow] = []
    now = datetime.now(UTC)
    cutoff = now - SIX_YEARS

    sem = asyncio.Semaphore(workers)

    async def worker(repo: RepoRow):
        async with sem:
            owner, name = repo.repo_full_name.split("/", 1)
            since = since_override or repo.visit_date or cutoff
            act = await gh.repo_activity(owner, name, since)
            reason = None
            # If repo is stale (>6 years), skip
            if act.pushed_at and act.pushed_at < cutoff:
                state.set_status(repo.repo_full_name, "stale")
                return
            # changed if commits since, pushedAt newer than visit_date/since, or updatedAt newer
            if (act.commits_since or 0) > 0:
                reason = "commits"
            elif act.pushed_at and since and act.pushed_at > since:
                reason = "pushed"
            elif act.updated_at and since and act.updated_at > since:
                reason = "updated"
            # Update metadata in state
            state.update_repo_meta(
                repo.repo_full_name,
                github_id=act.github_id,
                pushed_at=act.pushed_at,
                updated_at=act.updated_at,
                stars=act.stars,
                last_checked=now,
                status=("changed" if reason else "unchanged"),
            )
            if reason:
                changed.append(
                    ChangeRow(
                        repo_full_name=repo.repo_full_name,
                        pushed_at=act.pushed_at,
                        updated_at=act.updated_at,
                        stars=act.stars,
                        reason=reason,
                    )
                )

    tasks = [worker(r) for r in state.iter_repos()]
    await asyncio.gather(*tasks)
    return changed


async def fetch_repos(
    *,
    state: State,
    gh: GitHubClient,
    out_dir: Path,
    mirror_dir: Path,
    max_file_bytes: int,
    languages: list[str] | None = None,
    respect_optouts: bool = True,
    workers: int = 8,
    ty_analysis: bool = True,
    hf_like: bool = False,
) -> None:
    sem = asyncio.Semaphore(workers)
    changed = state.get_changed_repos()
    if not changed:
        return
    try:
        # lightweight progress message
        print(f"Fetching {len(changed)} repos …")
    except Exception:
        pass

    # Load simple opt-out list if present
    opt_outs: set[str] = set()
    if respect_optouts:
        for candidate in [Path("opt_outs.txt"), Path("opt-outs.txt"), Path("optouts.txt")]:
            if candidate.exists():
                opt_outs = {
                    line.strip()
                    for line in candidate.read_text().splitlines()
                    if line.strip() and not line.startswith("#")
                }
                break

    async def run_repo(repo: RepoRow) -> None:
        async with sem:
            # delegate to helper to reduce complexity
            await _process_repo(
                repo,
                gh=gh,
                state=state,
                mirror_dir=mirror_dir,
                out_dir=out_dir,
                max_file_bytes=max_file_bytes,
                languages=languages,
                respect_optouts=respect_optouts,
                opt_outs=opt_outs,
                ty_analysis=ty_analysis,
                hf_like=hf_like,
            )

    await asyncio.gather(*(run_repo(r) for r in changed))


async def _process_repo(
    repo: RepoRow,
    *,
    gh: GitHubClient,
    state: State,
    mirror_dir: Path,
    out_dir: Path,
    max_file_bytes: int,
    languages: list[str] | None,
    respect_optouts: bool,
    opt_outs: set[str],
    ty_analysis: bool,
    hf_like: bool,
) -> None:
    if respect_optouts and repo.repo_full_name in opt_outs:
        state.set_status(repo.repo_full_name, "optout")
        return
    owner, name = repo.repo_full_name.split("/", 1)
    try:
        resp = await gh.repo_tarball(owner, name, "HEAD")
        tar_bytes = await resp.aread()
    except Exception:
        # Mark as error and skip this repository instead of failing the whole run
        state.set_status(repo.repo_full_name, "error")
        return
    tar_path = mirror_dir / f"{owner}__{name}.tar.gz"
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tar_path.write_bytes(tar_bytes)

    file_entries = []
    hf_entries: list[tuple[str, bytes, str | None]] = []
    ty_report: list[dict] = []
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile() or m.size > max_file_bytes:
                continue
            path = "/".join(Path(m.name).parts[1:])
            if not path:
                continue
            f = tf.extractfile(m)
            if not f:
                continue
            try:
                raw = f.read()
            finally:
                f.close()
            text = raw.decode("utf-8", errors="replace")
            if not should_keep_file(path, text, languages=languages):
                continue
            lang = detect_language(path)
            if lang == "Python":
                from .analysis import python_keep_by_ty, run_ty_on_source

                if not python_keep_by_ty(path, text):
                    continue
                if ty_analysis:
                    issues = run_ty_on_source(text, filename=path)
                    for iss in issues:
                        ty_report.append(
                            {
                                "path": path,
                                "code": iss.code,
                                "message": iss.message,
                                "severity": iss.severity,
                                "line": iss.line,
                                "column": iss.column,
                            }
                        )
            file_entries.append((path, raw, lang))
            if hf_like:
                hf_entries.append((path, raw, lang))

    from .manifest import (
        build_hf_repo_record,
        build_manifest,
        save_hf_repo_record,
        save_manifest_jsonl,
    )

    manifest = build_manifest(repo.repo_full_name, file_entries)
    out_path = out_dir / f"{owner}__{name}.jsonl"
    save_manifest_jsonl(manifest, out_path)
    if hf_like:
        gh_meta = None
        try:
            # Fetch richer repo metadata to populate HF-like fields
            gh_meta = await gh.repo_activity(owner, name, None)
        except Exception:
            gh_meta = None
        hf_record = build_hf_repo_record(repo, hf_entries, gh_meta)
        save_hf_repo_record(hf_record, out_dir / f"{owner}__{name}.hf.json")
    state.update_repo_meta(repo.repo_full_name, visit_date=datetime.now(UTC), status="fetched")
    if ty_analysis and ty_report:
        import json

        (out_dir / f"{owner}__{name}.analysis.json").write_text(
            json.dumps(
                {"repo": repo.repo_full_name, "issues": ty_report}, ensure_ascii=False, indent=2
            ),
            encoding="utf-8",
        )
