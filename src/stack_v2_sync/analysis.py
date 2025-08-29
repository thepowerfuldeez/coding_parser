import ast
import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class TyIssue:
    code: str
    message: str
    severity: str
    line: int
    column: int


def _has_cli(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def run_ty_on_source(code: str, filename: str = "<mem>") -> list[TyIssue]:
    """Run Astral's `ty` CLI on provided code string, parse JSON output into issues.

    This assumes a CLI of the form: `ty --format json <file>`.
    If the CLI is not available or fails, returns an empty list.
    """
    if not _has_cli("ty"):
        return []
    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td) / (Path(filename).name or "file.py")
        tmp_path.write_text(code, encoding="utf-8")
        try:
            # Try common JSON flags; fallback to plain
            proc = subprocess.run(
                ["ty", "--format", "json", str(tmp_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            out = proc.stdout.strip()
            if not out:
                return []
            issues: list[TyIssue] = []
            try:
                data = json.loads(out)
                # Expecting a list of diagnostics-like objects
                for item in data if isinstance(data, list) else []:
                    code = str(item.get("code") or item.get("rule") or "")
                    msg = str(item.get("message") or "")
                    sev = str(item.get("severity") or item.get("level") or "info")
                    line = int(item.get("line") or item.get("line_start") or 0)
                    col = int(item.get("column") or item.get("col_start") or 0)
                    issues.append(
                        TyIssue(code=code, message=msg, severity=sev, line=line, column=col)
                    )
                return issues
            except json.JSONDecodeError:
                return []
        except Exception:
            return []


class _ASTGuard(ast.NodeVisitor):
    def __init__(self) -> None:
        self.suspicious = False

    def visit_Call(self, node: ast.Call) -> None:
        # Detect eval/exec/compile with dynamic code
        callee = None
        if isinstance(node.func, ast.Name):
            callee = node.func.id
        elif isinstance(node.func, ast.Attribute):
            callee = node.func.attr
        if callee in {"eval", "exec", "compile"}:
            self.suspicious = True
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            if node.func.value.id in {"subprocess", "os"} and node.func.attr in {
                "system",
                "popen",
                "Popen",
                "call",
                "run",
            }:
                # crude subprocess/system usage
                self.suspicious = True
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name in {"pickle", "marshal"}:
                self.suspicious = True
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module in {"pickle", "marshal"}:
            self.suspicious = True
        self.generic_visit(node)


def ast_dynamic_code_guard(code: str) -> bool:
    """Return False if code hits suspicious dynamic execution patterns."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        # Keep syntactically-bad files out as well
        return False
    guard = _ASTGuard()
    guard.visit(tree)
    return not guard.suspicious


def python_keep_by_ty(path: str, text: str) -> bool:
    """Decide whether to keep a Python file using ty analysis and AST fallback.

    - If `ty` is present and returns diagnostics with severity "error", drop file.
    - Drop files with obvious dynamic execution patterns (eval/exec/compile, os.system, subprocess).
    """
    issues = run_ty_on_source(text, filename=path)
    for d in issues:
        if d.severity.lower() in {"error", "fatal"}:
            return False
    return ast_dynamic_code_guard(text)
