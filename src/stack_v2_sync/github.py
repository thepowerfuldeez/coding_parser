import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential

GITHUB_GRAPHQL = "https://api.github.com/graphql"
GITHUB_REST = "https://api.github.com"


@dataclass(slots=True)
class RepoActivity:
    repo_full_name: str
    github_id: int | None
    created_at: datetime | None
    pushed_at: datetime | None
    updated_at: datetime | None
    stars: int | None
    forks: int | None
    primary_language: str | None
    license_spdx: str | None
    commits_since: int | None


class TokenPool:
    def __init__(self, tokens: list[str]):
        self.tokens = [t for t in tokens if t]
        if not self.tokens:
            raise ValueError("No GitHub tokens provided")
        self._idx = 0
        self._lock = asyncio.Lock()

    async def next(self) -> str:
        async with self._lock:
            tok = self.tokens[self._idx]
            self._idx = (self._idx + 1) % len(self.tokens)
            return tok


class GitHubClient:
    def __init__(self, tokens: list[str]):
        self.pool = TokenPool(tokens)
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0),
            http2=True,
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        )

    async def close(self):
        await self._client.aclose()

    async def _graphql(self, query: str, variables: dict) -> dict:
        token = await self.pool.next()
        headers = {"Authorization": f"Bearer {token}"}

        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type(httpx.HTTPError),
            wait=wait_exponential(min=1, max=20),
            stop=stop_after_attempt(5),
            reraise=True,
        ):
            with attempt:
                resp = await self._client.post(
                    GITHUB_GRAPHQL, json={"query": query, "variables": variables}, headers=headers
                )
                resp.raise_for_status()
                data = resp.json()
                if "errors" in data:
                    # Rate limiting or bad query
                    raise httpx.HTTPError(str(data["errors"]))
                return data["data"]

    async def repo_activity(self, owner: str, name: str, since: datetime | None) -> RepoActivity:
        since_iso = since.astimezone(UTC).isoformat() if since else None
        query = """
        query RepoActivity($owner: String!, $name: String!, $since: GitTimestamp) {
          rateLimit { remaining resetAt }
          repository(owner: $owner, name: $name) {
            id
            databaseId
            createdAt
            pushedAt
            updatedAt
            stargazerCount
            forkCount
            primaryLanguage { name }
            licenseInfo { spdxId }
            defaultBranchRef {
              name
              target {
                ... on Commit {
                  oid
                  history(since: $since) { totalCount }
                }
              }
            }
          }
        }
        """
        variables = {"owner": owner, "name": name, "since": since_iso}
        data = await self._graphql(query, variables)
        repo = data.get("repository") or {}

        def parse_dt(s: str | None) -> datetime | None:
            if not s:
                return None
            return datetime.fromisoformat(s.replace("Z", "+00:00"))

        return RepoActivity(
            repo_full_name=f"{owner}/{name}",
            github_id=repo.get("databaseId"),
            created_at=parse_dt(repo.get("createdAt")),
            pushed_at=parse_dt(repo.get("pushedAt")),
            updated_at=parse_dt(repo.get("updatedAt")),
            stars=repo.get("stargazerCount"),
            forks=repo.get("forkCount"),
            primary_language=((repo.get("primaryLanguage") or {}).get("name")),
            license_spdx=((repo.get("licenseInfo") or {}).get("spdxId")),
            commits_since=(
                (repo.get("defaultBranchRef") or {})
                .get("target", {})
                .get("history", {})
                .get("totalCount")
            ),
        )

    async def repo_tarball(self, owner: str, name: str, ref: str = "HEAD") -> httpx.Response:
        token = await self.pool.next()
        base_headers = {"Authorization": f"Bearer {token}"}
        url = f"{GITHUB_REST}/repos/{owner}/{name}/tarball/{ref}"
        resp = await self._client.get(url, headers=base_headers, follow_redirects=True)
        # Some repos respond 415 when explicit binary Accept is set; retry via codeload as fallback
        if resp.status_code == 415:
            alt = f"https://codeload.github.com/{owner}/{name}/tar.gz/{ref}"
            resp = await self._client.get(alt, headers=base_headers, follow_redirects=True)
        resp.raise_for_status()
        return resp
