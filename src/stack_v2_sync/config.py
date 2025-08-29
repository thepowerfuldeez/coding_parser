import os
from dataclasses import dataclass


@dataclass(slots=True)
class Settings:
    github_tokens: list[str]

    @staticmethod
    def from_env() -> "Settings":
        tokens = os.getenv("GITHUB_TOKENS", "")
        token_list = [t.strip() for t in tokens.split(",") if t.strip()]
        return Settings(github_tokens=token_list)
