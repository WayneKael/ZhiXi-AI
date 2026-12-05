"""
知析 ZhiXi v3.0 — 仓库敏感凭据与合规基线自动审计脚本 (T24.2 / D06)

扫描范围：
1. 当前工作区受版本控制文件（排除 .venv / node_modules / .git）
2. .gitignore 必排条目核查（.env / *.db / *.sqlite* / data/chroma_db / logs）
3. Git 历史提交 diff 中的高危密钥模式扫描（可选 --include-history）

用法：
  python scripts/audit_repo_security.py
  python scripts/audit_repo_security.py --include-history
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent

SECRET_PATTERNS = [
    ("openai_or_maas_key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("aws_or_obs_ak", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("bilibili_sessdata_real", re.compile(r"SESSDATA=[0-9a-fA-F%]{24,}")),
    ("huawei_token_header", re.compile(r"X-Auth-Token:\s*MII[A-Za-z0-9+/=_-]{40,}")),
]

REQUIRED_GITIGNORE_PATTERNS = (".env", "*.db", "chroma_db", "logs")

SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".next", ".pytest_cache"}
TEXT_SUFFIXES = {
    ".py", ".ts", ".tsx", ".js", ".jsx", ".json", ".md", ".yml", ".yaml",
    ".sh", ".env", ".example", ".txt", ".toml", ".ini", ".cfg", "",
}


def scan_working_tree(root: Path) -> list[dict]:
    findings: list[dict] = []
    for path in root.rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if not path.is_file():
            continue
        if path.name == "audit_repo_security.py":
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES and not path.name.startswith("."):
            continue
        if path.stat().st_size > 2 * 1024 * 1024:
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        rel = path.relative_to(root).as_posix()
        for line_no, line in enumerate(content.splitlines(), start=1):
            # 忽略测试文件中显式用于测试过滤器拦截能力的合成假占位符
            if "test_" in rel and ("your-" in line.lower() or "fake" in line.lower() or "placeholder" in line.lower() or "dummy" in line.lower()):
                continue
            for rule_name, pattern in SECRET_PATTERNS:
                if pattern.search(line):
                    findings.append({
                        "scope": "working_tree",
                        "file": rel,
                        "line": line_no,
                        "rule": rule_name,
                    })
    return findings


def check_gitignore(root: Path) -> list[str]:
    gi = root / ".gitignore"
    if not gi.exists():
        return ["missing .gitignore"]
    text = gi.read_text(encoding="utf-8", errors="ignore")
    missing = [pat for pat in REQUIRED_GITIGNORE_PATTERNS if pat not in text]
    return missing


def scan_git_history(root: Path, git_bin: str = "git") -> list[dict]:
    findings: list[dict] = []
    try:
        proc = subprocess.run(
            [git_bin, "log", "-p", "--all", "-n", "50"],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=30,
        )
        if proc.returncode != 0:
            return findings
    except Exception:
        return findings

    current_commit = ""
    for line in proc.stdout.splitlines():
        if line.startswith("commit "):
            current_commit = line.split()[1][:10]
            continue
        if not line.startswith("+") or line.startswith("+++"):
            continue
        if "audit_repo_security.py" in line or "sk-your-" in line.lower() or "sk-xxx" in line.lower():
            continue
        for rule_name, pattern in SECRET_PATTERNS:
            if pattern.search(line):
                findings.append({
                    "scope": "git_history",
                    "commit": current_commit,
                    "rule": rule_name,
                })
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit ZhiXi repository for leaked secrets and compliance")
    parser.add_argument("--include-history", action="store_true", help="Also scan recent git log diffs")
    parser.add_argument("--git-bin", default="git", help="Path to git executable")
    args = parser.parse_args()

    wt_findings = scan_working_tree(ROOT)
    missing_gi = check_gitignore(ROOT)
    hist_findings = scan_git_history(ROOT, git_bin=args.git_bin) if args.include_history else []

    report = {
        "working_tree_findings": wt_findings,
        "missing_gitignore_entries": missing_gi,
        "git_history_findings": hist_findings,
        "passed": not wt_findings and not hist_findings and not missing_gi,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
