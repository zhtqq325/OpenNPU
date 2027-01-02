#!/usr/bin/env python3
"""OpenNPU pre-publish gate.

Read-only checks for GitHub readiness. The only file this tool writes is the
Markdown gate report (``publish_gate/GATE_REPORT.md`` by default). It never
pushes, never calls the GitHub API, and never edits repository content.

Exit codes: 0 = no blocking failure, 1 = at least one blocking failure.
Warnings do not fail the gate unless ``--strict`` escalates community-standard
warnings. SKIPPED checks are not PASSes; see the report scope note.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

GATE_VERSION = "1.0.0"
GATE_DIR = Path(__file__).resolve().parent
REPO_ROOT = GATE_DIR.parent

PASS = "PASS"
FAIL = "FAIL"
WARN = "WARN"
SKIP = "SKIP"

MIB = 1024 * 1024
GIB = 1024 * MIB

SKIP_DIRS_ALWAYS = {
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".tox",
    ".idea",
}
CONTENT_SKIP_DIRS = SKIP_DIRS_ALWAYS | {"publish_gate"}
MAX_TEXT_SCAN = 4 * MIB

BUILD_DIR_NAMES = {
    "build",
    "obj_dir",
    "dist",
    "cmakefiles",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".tox",
    ".eggs",
    "node_modules",
    ".venv",
    "venv",
}
ARTIFACT_SUFFIXES = {
    ".o",
    ".a",
    ".so",
    ".dylib",
    ".dll",
    ".exe",
    ".elf",
    ".ko",
    ".mod",
    ".vcd",
    ".fst",
    ".ghw",
    ".zip",
    ".tar",
    ".gz",
    ".tgz",
    ".whl",
    ".bit",
    ".dcp",
    ".jou",
    ".log",
}
WEIGHT_SUFFIXES = {".gguf", ".safetensors", ".pt", ".pth", ".ckpt", ".onnx"}

SECRET_PATTERNS = [
    (
        "private-key-block",
        re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"),
    ),
    ("aws-access-key-id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    (
        "github-token",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{50,})\b"),
    ),
    ("google-api-key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("slack-token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b")),
    ("stripe-live-key", re.compile(r"\bsk_live_[0-9A-Za-z]{20,}\b")),
    (
        "db-credential-url",
        re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://[^/\s:@]+:[^/\s@]+@[^\s]+"),
    ),
    (
        "personal-home-path",
        re.compile(
            r"(?:/home/(?!(?:user|username|you|example|runner|travis|circleci|vscode|node|shared)/)[A-Za-z0-9._-]+/"
            r"|/Users/(?!(?:user|username|you|example|shared)/)[A-Za-z0-9._-]+/"
            r"|[A-Za-z]:\\Users\\[A-Za-z0-9._-]+)"
        ),
    ),
]
GENERIC_SECRET = re.compile(
    r"""(?ix)\b(api[_-]?key|apikey|secret(?:[_-]?key)?|client[_-]?secret|access[_-]?token|auth[_-]?token|refresh[_-]?token|password|passwd|pwd)\b\s*[:=]\s*(?P<q>['"]?)(?P<val>[^\s'";,#]{8,})(?P=q)"""
)

PLACEHOLDER_VALUES = {
    "none",
    "null",
    "true",
    "false",
    "changeme",
    "change-me",
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "redacted",
    "placeholder",
    "dummy",
    "example",
    "test",
    "testing",
    "todo",
    "n/a",
}
PLACEHOLDER_PREFIXES = (
    "your_",
    "your-",
    "yourkey",
    "example",
    "sample",
    "dummy",
    "fake",
    "test",
    "placeholder",
    "redacted",
    "changeme",
    "change-me",
    "<",
    "${",
    "$",
    "{{",
    "...",
    "xxx",
    "****",
)
PLACEHOLDER_TOKENS = (
    "xxxx",
    "...",
    "<",
    ">",
    "${",
    "{{",
    "}}",
    "placeholder",
    "redacted",
    "changeme",
)
ENV_REFERENCE_TOKENS = (
    "os.environ",
    "os.getenv",
    "getenv(",
    "process.env",
    "env[",
    "nosec",
    "allowlist secret",
    "placeholder",
)

REQUIRED_GITIGNORE_PATTERNS = [
    ("build/", lambda line: line.rstrip("/") == "build"),
    ("obj_dir/", lambda line: line.rstrip("/") == "obj_dir"),
    ("*.o", lambda line: line == "*.o"),
    ("*.so", lambda line: line == "*.so"),
    ("*.a", lambda line: line == "*.a"),
    ("*.vcd", lambda line: line == "*.vcd"),
    ("*.fst", lambda line: line == "*.fst"),
    ("*.zip", lambda line: line == "*.zip"),
    ("*.whl", lambda line: line == "*.whl"),
    ("*.ko", lambda line: line == "*.ko"),
    (".env", lambda line: line in {".env", ".env*", "*.env"}),
    ("__pycache__/", lambda line: line.rstrip("/") == "__pycache__"),
]

ENV_EXAMPLE_NAMES = {
    ".env.example",
    ".env.sample",
    ".env.template",
    ".env.dist",
    ".env.defaults",
}
HARD_KEY_SUFFIXES = {".p12", ".pfx", ".jks", ".keystore", ".ppk", ".key"}
HARD_KEY_NAMES = {
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    ".netrc",
    ".git-credentials",
    ".pypirc",
}
SOURCE_SUFFIXES = {
    ".v",
    ".sv",
    ".vh",
    ".svh",
    ".vhd",
    ".py",
    ".c",
    ".h",
    ".cc",
    ".cpp",
    ".hpp",
    ".md",
    ".txt",
    ".yml",
    ".yaml",
}


# ISA prototype revisions shipped side by side. Every revision that exists in the
# checkout is licensed and tested; a missing revision is a SKIP, or a FAIL under
# --require-prototypes, so a new revision cannot silently escape the gate.
RTL_PROTOTYPES = ("isa_v01_rtl", "isa_v02_rtl", "isa_v03_rtl")
COMPILER_PROTOTYPES = (
    "isa_v01_compiler",
    "isa_v02_compiler",
    "isa_v03_compiler",
)
PROTOTYPES = RTL_PROTOTYPES + COMPILER_PROTOTYPES


@dataclass
class Result:
    category: str
    check: str
    status: str
    summary: str
    evidence: list[str] = field(default_factory=list)
    fix: str = ""


def human_size(size: int) -> str:
    if size >= GIB:
        return f"{size / GIB:.2f} GiB"
    if size >= MIB:
        return f"{size / MIB:.2f} MiB"
    if size >= 1024:
        return f"{size / 1024:.1f} KiB"
    return f"{size} B"


def md_code(text: str) -> str:
    return "`" + str(text).replace("`", "'").replace("\n", " ") + "`"


def tail_lines(text: str, count: int = 25, width: int = 300) -> list[str]:
    lines = [line.rstrip()[:width] for line in text.strip().splitlines() if line.strip()]
    return lines[-count:] if lines else ["(no output)"]


def detect_license(text: str) -> tuple[str | None, str]:
    low = text.lower()
    # License titles (and the GPL "Lesser" caveat) appear near the top. Keep the
    # head short so the GPL-2.0 preamble's mention of the LGPL is not mistaken
    # for an LGPL grant.
    head = low[:512]

    if "gnu affero general public license" in head:
        return "AGPL-3.0", "GNU Affero General Public License v3"
    if "gnu lesser general public license" in head:
        return "LGPL", "GNU Lesser General Public License"
    if "apache license" in head and "version 2.0" in head:
        return "Apache-2.0", "Apache License 2.0"
    if "gnu general public license" in head:
        if "version 3" in head:
            return "GPL-3.0", "GNU General Public License v3"
        if "version 2" in head:
            return "GPL-2.0", "GNU General Public License v2"
        return "GPL", "GNU General Public License (version not detected)"
    if "mozilla public license" in head and "2.0" in head:
        return "MPL-2.0", "Mozilla Public License 2.0"
    if "mit license" in head or "permission is hereby granted, free of charge" in head:
        return "MIT", "MIT License"
    if "redistribution and use in source and binary forms" in head:
        if "neither the name" in head:
            return "BSD-3-Clause", "BSD 3-Clause License"
        return "BSD-2-Clause", "BSD 2-Clause License"
    if "this is free and unencumbered software released into the public domain" in head:
        return "Unlicense", "The Unlicense"
    if "creative commons" in head and "cc0" in head:
        return "CC0-1.0", "Creative Commons Zero 1.0"
    if "boost software license" in head:
        return "BSL-1.0", "Boost Software License 1.0"
    if "gnu affero general public license" in low:
        return "AGPL-3.0", "GNU Affero General Public License v3"
    if "apache license" in low and "version 2.0" in low:
        return "Apache-2.0", "Apache License 2.0"
    if "mit license" in low or "permission is hereby granted, free of charge" in low:
        return "MIT", "MIT License"
    if "redistribution and use in source and binary forms" in low:
        if "neither the name" in low:
            return "BSD-3-Clause", "BSD 3-Clause License"
        return "BSD-2-Clause", "BSD 2-Clause License"
    match = re.search(r"SPDX-License-Identifier:\s*([A-Za-z0-9.+-]+)", text)
    if match:
        return match.group(1), match.group(1)
    return None, "unrecognized"


def is_placeholder(value: str, line: str, allow_env_name: bool = True) -> bool:
    raw = value.strip().strip("'\"")
    low = raw.lower().strip()
    if not raw or len(raw) < 8:
        return True
    if low in PLACEHOLDER_VALUES:
        return True
    if any(low.startswith(prefix) for prefix in PLACEHOLDER_PREFIXES):
        return True
    if any(token in low for token in PLACEHOLDER_TOKENS):
        return True
    if allow_env_name and re.fullmatch(r"[A-Z][A-Z0-9_]{2,}", raw):
        return True
    line_low = line.lower()
    if any(token in line_low for token in ENV_REFERENCE_TOKENS):
        return True
    return False


def is_url_placeholder(url: str) -> bool:
    low = url.lower()
    return any(
        token in low
        for token in (
            "example.",
            "localhost",
            "127.0.0.1",
            "user:pass",
            "username:password",
            "${",
            "{{",
            "<",
            ">",
            "your_",
        )
    )


def mask_secret(value: str) -> str:
    raw = value.strip()
    if len(raw) <= 8:
        return raw[:2] + "***"
    return f"{raw[:4]}... (len={len(raw)})"


def looks_like_artifact(rel: str) -> str | None:
    parts = rel.split("/")
    for part in parts[:-1]:
        if part.lower() in BUILD_DIR_NAMES or part.lower().endswith(".egg-info"):
            return "build directory"
    suffix = Path(parts[-1]).suffix.lower()
    if suffix in ARTIFACT_SUFFIXES:
        return f"artifact suffix {suffix}"
    return None


class Gate:
    def __init__(
        self,
        root: Path,
        *,
        strict: bool,
        skip_tests: bool,
        require_prototypes: bool,
        timeout: int,
    ) -> None:
        self.root = root
        self.strict = strict
        self.skip_tests = skip_tests
        self.require_prototypes = require_prototypes
        self.timeout = timeout
        self.results: list[Result] = []
        self._git_repo: bool | None = None
        self._tracked: set[str] | None = None
        self._env: dict[str, str] = {}

    def add(
        self,
        category: str,
        check: str,
        status: str,
        summary: str,
        evidence: list[str] | None = None,
        fix: str = "",
    ) -> None:
        self.results.append(
            Result(category, check, status, summary, evidence or [], fix)
        )

    def community_status(self) -> str:
        return FAIL if self.strict else WARN

    def rel(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.root).as_posix()
        except (ValueError, OSError):
            return path.as_posix()

    def p(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    def scaffold_note(self, rel: str, target: str) -> str:
        if not self.p("publish_gate", *rel.split("/")).exists():
            return ""
        return (
            f" Scaffold: publish_gate/{rel} → {target}; "
            "apply with publish_gate/apply_github_scaffold.sh."
        )

    def walk_files(self, skip_dirs: set[str]) -> list[Path]:
        files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(self.root, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
            for name in sorted(filenames):
                path = Path(dirpath) / name
                if path.is_symlink():
                    continue
                files.append(path)
        return files

    def read_text(self, path: Path, limit: int = MAX_TEXT_SCAN) -> str | None:
        try:
            with path.open("rb") as handle:
                data = handle.read(limit)
        except OSError:
            return None
        if b"\x00" in data[:8192]:
            return None
        return data.decode("utf-8", errors="replace")

    def run(
        self,
        cmd: list[str],
        *,
        cwd: Path | None = None,
        timeout: int | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> tuple[int, str, float]:
        env = os.environ.copy()
        env.update(
            {
                "LC_ALL": "C",
                "LANG": "C",
                "PYTHONDONTWRITEBYTECODE": "1",
                "GIT_OPTIONAL_LOCKS": "0",
                "GIT_TERMINAL_PROMPT": "0",
            }
        )
        if extra_env:
            env.update(extra_env)
        started = time.time()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(cwd or self.root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                timeout=timeout or self.timeout,
            )
            return proc.returncode, proc.stdout or "", time.time() - started
        except FileNotFoundError:
            return 127, f"command not found: {cmd[0]}", time.time() - started
        except subprocess.TimeoutExpired as exc:
            output = exc.stdout or ""
            if isinstance(output, bytes):
                output = output.decode("utf-8", errors="replace")
            return (
                124,
                output + f"\n[timeout after {timeout or self.timeout}s]",
                time.time() - started,
            )
        except OSError as exc:
            return 126, f"cannot execute {cmd[0]}: {exc}", time.time() - started

    def command_string(self, cmd: list[str]) -> str:
        return " ".join(shlex.quote(part) for part in cmd)

    def is_git_repo(self) -> bool:
        if self._git_repo is None:
            if not shutil.which("git"):
                self._git_repo = False
            else:
                rc, out, _ = self.run(
                    ["git", "rev-parse", "--is-inside-work-tree"], timeout=30
                )
                self._git_repo = rc == 0 and out.strip() == "true"
        return self._git_repo

    def tracked_files(self) -> set[str] | None:
        if not self.is_git_repo():
            return None
        if self._tracked is None:
            rc, out, _ = self.run(["git", "ls-files", "-z"], timeout=60)
            self._tracked = (
                {item for item in out.split("\0") if item} if rc == 0 else set()
            )
        return self._tracked

    def is_ignored(self, rel: str) -> bool | None:
        if not self.is_git_repo():
            return None
        rc, _, _ = self.run(["git", "check-ignore", "-q", "--", rel], timeout=30)
        if rc == 0:
            return True
        if rc == 1:
            return False
        return None

    def tool_version(self, cmd: list[str]) -> str:
        if not shutil.which(cmd[0]):
            return "not found"
        rc, out, _ = self.run(cmd, timeout=20)
        first = out.strip().splitlines()[0] if out.strip() else ""
        return first if rc == 0 and first else "not available"

    def collect_environment(self) -> None:
        self._env = {
            "python": f"{sys.version.split()[0]} ({sys.executable})",
            "platform": sys.platform,
            "git": self.tool_version(["git", "--version"]),
            "make": self.tool_version(["make", "--version"]),
            "verilator": self.tool_version(["verilator", "--version"]),
            "pytest": self.tool_version([sys.executable, "-B", "-m", "pytest", "--version"]),
            "pyyaml": "installed"
            if importlib.util.find_spec("yaml")
            else "not installed",
        }
        for proto in PROTOTYPES:
            self._env[proto] = "present" if self.p(proto).is_dir() else "absent"
        if self._env["pytest"].startswith("pytest "):
            self._env["pytest"] = self._env["pytest"].splitlines()[0]

    # ------------------------------------------------------------------ license

    def check_license(self) -> None:
        category = "License & provenance"
        license_spdx: str | None = None
        license_path = self.p("LICENSE")
        if not license_path.is_file():
            self.add(
                category,
                "root-license",
                FAIL,
                "LICENSE is missing at the repository root.",
                ["expected file: LICENSE"],
                "Add the project license text at the repository root. Do not "
                "assume a license: if the intended license is Apache-2.0 (as "
                "NOTICE states), add the full Apache-2.0 text and keep NOTICE.",
            )
        elif license_path.stat().st_size == 0:
            self.add(
                category,
                "root-license",
                FAIL,
                "LICENSE exists but is empty.",
                [self.rel(license_path)],
                "Replace the empty file with the complete license text.",
            )
        else:
            data = license_path.read_bytes()
            text = data.decode("utf-8", errors="replace")
            spdx, label = detect_license(text)
            first_line = next(
                (line.strip() for line in text.splitlines() if line.strip()), ""
            )
            digest = hashlib.sha256(data).hexdigest()
            evidence = [
                f"file={self.rel(license_path)}",
                f"size={len(data)} bytes",
                f"sha256={digest}",
                f"first line={first_line}",
            ]
            if spdx is None:
                self.add(
                    category,
                    "root-license",
                    WARN,
                    "LICENSE exists but its type was not recognized; manual review required.",
                    evidence,
                    "Confirm the license text and add an SPDX identifier. The "
                    "gate does not guess or validate license compatibility.",
                )
            elif spdx.startswith("AGPL"):
                self.add(
                    category,
                    "root-license",
                    FAIL,
                    f"Root license is {label} ({spdx}); AGPL is incompatible with the project's stated distribution policy.",
                    evidence,
                    "Replace the root license or isolate AGPL material. Seek legal review.",
                )
            else:
                license_spdx = spdx
                self.add(
                    category,
                    "root-license",
                    PASS,
                    f"Detected {label} ({spdx}).",
                    evidence,
                )

        notice_path = self.p("NOTICE")
        if notice_path.is_file():
            notice_text = self.read_text(notice_path, 200_000) or ""
            notice_line = next(
                (line.strip() for line in notice_text.splitlines() if line.strip()), ""
            )
            self.add(
                category,
                "notice",
                PASS,
                "NOTICE is present.",
                [f"file={self.rel(notice_path)}", f"first line={notice_line}"],
            )
        else:
            self.add(
                category,
                "notice",
                WARN,
                "NOTICE is missing.",
                ["expected file: NOTICE"],
                "If the project includes Apache-2.0 material with an upstream "
                "NOTICE, retain it. Otherwise document copyright and component "
                "licenses in NOTICE.",
            )

        license_dir = self.p("LICENSES")
        if license_dir.is_dir():
            component_files = sorted(
                path for path in license_dir.rglob("*") if path.is_file()
            )
            agpl_components: list[str] = []
            detected: list[str] = []
            for path in component_files:
                text = self.read_text(path, 200_000) or ""
                spdx, label = detect_license(text)
                if spdx and spdx.startswith("AGPL"):
                    agpl_components.append(f"{self.rel(path)} ({spdx})")
                detected.append(f"{self.rel(path)} → {spdx or 'unrecognized'}")
            if agpl_components:
                self.add(
                    category,
                    "component-licenses",
                    FAIL,
                    "AGPL component license text found under LICENSES/.",
                    agpl_components,
                    "Remove AGPL components or isolate them outside this repository.",
                )
            elif component_files:
                self.add(
                    category,
                    "component-licenses",
                    PASS,
                    f"Found {len(component_files)} component license file(s).",
                    detected,
                )
            else:
                self.add(
                    category,
                    "component-licenses",
                    WARN,
                    "LICENSES/ exists but contains no files.",
                    [self.rel(license_dir)],
                    "Add component license texts or remove the empty directory.",
                )
        else:
            self.add(
                category,
                "component-licenses",
                PASS,
                "No component license directory; single root license.",
                ["LICENSES/ absent"],
            )

        agpl_hits: list[str] = []
        for path in self.walk_files(CONTENT_SKIP_DIRS):
            name = path.name.upper()
            is_license_file = name.startswith(("LICENSE", "COPYING", "NOTICE"))
            suffix = path.suffix.lower()
            if not is_license_file and suffix not in SOURCE_SUFFIXES:
                continue
            head = self.read_text(path, 16_384)
            if not head:
                continue
            lower = head.lower()
            if is_license_file and "affero" in lower:
                agpl_hits.append(f"{self.rel(path)}: contains AGPL license text")
                continue
            for match in re.finditer(
                r"SPDX-License-Identifier:\s*([^\n*]+)", head, re.IGNORECASE
            ):
                if "AGPL" in match.group(1).upper():
                    agpl_hits.append(
                        f"{self.rel(path)}: SPDX {match.group(1).strip()}"
                    )
            if suffix in SOURCE_SUFFIXES and "gnu affero general public license" in lower:
                agpl_hits.append(f"{self.rel(path)}: mentions GNU Affero GPL")
        if agpl_hits:
            self.add(
                category,
                "agpl-scan",
                FAIL,
                "AGPL markers were found in license files or source headers.",
                agpl_hits[:25],
                "Remove AGPL code from this repository. If it is evaluation-only, "
                "keep it external and document the exclusion.",
            )
        else:
            self.add(
                category,
                "agpl-scan",
                PASS,
                "No AGPL license text or AGPL SPDX headers detected.",
                [f"scanned {len(self.walk_files(CONTENT_SKIP_DIRS))} files (excluding .git and publish_gate/)"],
            )

        third_party_doc = self.p("docs", "third_party_licenses.md")
        if third_party_doc.is_file():
            doc_text = self.read_text(third_party_doc, 500_000) or ""
            if re.search(r"AGPL", doc_text, re.IGNORECASE):
                flat = re.sub(r"[*_`>#]", " ", doc_text.lower())
                flat = re.sub(r"\s+", " ", flat)
                markers = {
                    "no committed third-party weights": (
                        "no third-party pretrained model weights are committed" in flat
                    ),
                    "external-evaluation-only policy": (
                        "external evaluation-only models" in flat
                    ),
                    "never redistributed": "never redistributed" in flat,
                    "zero AGPL code": "zero agpl code" in flat,
                    "YOLOv8n marked external-only": (
                        "external evaluation weights only" in flat
                        and "zero agpl code or weights redistributed" in flat
                    ),
                }
                missing = [name for name, present in markers.items() if not present]
                agpl_lines = [
                    line.strip()[:240]
                    for line in doc_text.splitlines()
                    if "agpl" in line.lower()
                ]
                evidence = [
                    f"file={self.rel(third_party_doc)}",
                    "policy markers present: "
                    + "; ".join(name for name, present in markers.items() if present),
                ]
                evidence.extend(f"AGPL line: {line}" for line in agpl_lines[:4])
                if not agpl_hits and not missing:
                    self.add(
                        category,
                        "agpl-documentation",
                        PASS,
                        "AGPL-3.0 is documented as external-evaluation-only and not redistributed; no AGPL code or SPDX headers were found.",
                        evidence,
                        "Keep the policy text and re-check before each release. This "
                        "is a documentation review, not a legal conclusion; copyright "
                        "holders should confirm the final distribution policy.",
                    )
                elif agpl_hits:
                    self.add(
                        category,
                        "agpl-documentation",
                        WARN,
                        "The policy says AGPL is external-only, but AGPL material was found elsewhere in the tree.",
                        evidence + ["See the agpl-scan failure above."],
                        "Remove the AGPL material or correct the policy. Do not rely "
                        "on documentation to cure a redistribution problem.",
                    )
                else:
                    self.add(
                        category,
                        "agpl-documentation",
                        WARN,
                        "AGPL-3.0 is mentioned, but the external-only/no-redistribution policy is not fully explicit.",
                        evidence
                        + ["missing policy marker(s): " + ", ".join(missing)],
                        "Add explicit wording that AGPL code/weights are (1) external "
                        "evaluation only, (2) never redistributed in this repository "
                        "or prebuilt packs, and (3) not covered by the root license. "
                        "Have the copyright holders confirm; this is not legal advice.",
                    )
            else:
                self.add(
                    category,
                    "agpl-documentation",
                    PASS,
                    "Third-party license inventory is present and has no AGPL mention.",
                    [f"file={self.rel(third_party_doc)}"],
                )
        else:
            self.add(
                category,
                "agpl-documentation",
                WARN,
                "No docs/third_party_licenses.md inventory found.",
                ["expected: docs/third_party_licenses.md"],
                "Document third-party code/weight provenance and licenses.",
            )

        vendored_dirs = [
            name
            for name in ("third_party", "thirdparty", "vendor", "external")
            if self.p(name).is_dir()
        ]
        if vendored_dirs:
            unclear: list[str] = []
            clear: list[str] = []
            for name in vendored_dirs:
                entries = [
                    path
                    for path in self.p(name).iterdir()
                    if path.is_file()
                    and path.name.upper().startswith(
                        ("LICENSE", "COPYING", "NOTICE", "README")
                    )
                ]
                (clear if entries else unclear).append(name)
            if unclear:
                self.add(
                    category,
                    "vendored-code",
                    WARN,
                    "Vendored third-party directories lack a local license/README.",
                    unclear,
                    "Add provenance and license files, or remove the vendored code.",
                )
            if clear:
                self.add(
                    category,
                    "vendored-code",
                    PASS,
                    "Vendored directories carry license/provenance files.",
                    clear,
                )
        else:
            self.add(
                category,
                "vendored-code",
                PASS,
                "No vendored third-party directories detected.",
                ["checked: third_party/, thirdparty/, vendor/, external/"],
            )

        weight_hits: list[str] = []
        small_weights: list[str] = []
        for path in self.walk_files(SKIP_DIRS_ALWAYS):
            suffix = path.suffix.lower()
            parts = {part.lower() for part in path.parts}
            is_weight = suffix in WEIGHT_SUFFIXES or (
                suffix == ".bin" and bool(parts & {"models", "model", "weights", "checkpoints"})
            )
            if not is_weight:
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if size >= MIB:
                weight_hits.append(f"{self.rel(path)} ({human_size(size)})")
            else:
                small_weights.append(f"{self.rel(path)} ({human_size(size)})")
        if weight_hits:
            self.add(
                category,
                "model-weights",
                WARN,
                "Possible model weight files are tracked or present in the tree.",
                weight_hits[:25],
                "Do not commit weights. Publish them as GitHub Release assets or "
                "Hugging Face artifacts, record upstream licenses, and keep "
                "docs/third_party_licenses.md current.",
            )
        else:
            evidence = ["no weight file >= 1 MiB found"]
            if small_weights:
                evidence.append(
                    f"{len(small_weights)} small fixture(s) below 1 MiB: "
                    + ", ".join(small_weights[:5])
                )
            self.add(
                category,
                "model-weights",
                PASS,
                "No large model weight files detected.",
                evidence,
            )

        for proto in PROTOTYPES:
            proto_dir = self.p(proto)
            if not proto_dir.is_dir():
                self.add(
                    category,
                    f"prototype-license:{proto}",
                    SKIP,
                    f"{proto}/ is not present in this checkout; license/header check skipped.",
                    [f"expected directory: {proto}/"],
                    "Run the gate where the prototype exists before publishing it.",
                )
                continue
            license_files = sorted(
                path
                for path in proto_dir.iterdir()
                if path.is_file()
                and path.name.upper().startswith(("LICENSE", "COPYING", "NOTICE"))
            )
            header_files: list[str] = []
            agpl_proto: list[str] = []
            for path in proto_dir.rglob("*"):
                if not path.is_file() or path.suffix.lower() not in SOURCE_SUFFIXES:
                    continue
                head = self.read_text(path, 16_384)
                if not head:
                    continue
                lower = head.lower()
                if "spdx-license-identifier" in lower or "copyright" in lower:
                    header_files.append(self.rel(path))
                for match in re.finditer(
                    r"SPDX-License-Identifier:\s*([^\n*]+)", head, re.IGNORECASE
                ):
                    if "AGPL" in match.group(1).upper():
                        agpl_proto.append(f"{self.rel(path)}: {match.group(1).strip()}")
            if agpl_proto:
                self.add(
                    category,
                    f"prototype-license:{proto}",
                    FAIL,
                    f"{proto}/ contains AGPL SPDX headers.",
                    agpl_proto[:15],
                    "Replace AGPL headers or remove the AGPL sources.",
                )
                continue
            if license_files:
                spdx, label = detect_license(
                    self.read_text(license_files[0], 200_000) or ""
                )
                if spdx and spdx.startswith("AGPL"):
                    self.add(
                        category,
                        f"prototype-license:{proto}",
                        FAIL,
                        f"{proto}/ declares {label} ({spdx}).",
                        [self.rel(license_files[0])],
                        "Use a compatible license and document it in NOTICE.",
                    )
                elif license_spdx and spdx and spdx != license_spdx:
                    self.add(
                        category,
                        f"prototype-license:{proto}",
                        WARN,
                        f"{proto}/ uses {spdx}, while the root LICENSE is {license_spdx}.",
                        [f"{self.rel(license_files[0])} → {spdx}"],
                        "Document the per-directory license in NOTICE and README.",
                    )
                else:
                    self.add(
                        category,
                        f"prototype-license:{proto}",
                        PASS,
                        f"{proto}/ carries a license file ({spdx or 'unrecognized'}).",
                        [self.rel(path) for path in license_files],
                    )
            elif header_files:
                self.add(
                    category,
                    f"prototype-license:{proto}",
                    PASS,
                    f"{proto}/ has no standalone license file, but {len(header_files)} file(s) carry SPDX/copyright headers.",
                    header_files[:10],
                    "Consider adding a top-level LICENSE/README license section for clarity.",
                )
            else:
                self.add(
                    category,
                    f"prototype-license:{proto}",
                    FAIL,
                    f"{proto}/ has no license file and no SPDX/copyright headers.",
                    [f"directory: {proto}/"],
                    "Add a LICENSE/COPYING file or SPDX + copyright headers to the "
                    "prototype sources before publishing.",
                )

    # ------------------------------------------------------------------ secrets

    def check_secrets(self) -> None:
        category = "Sensitive information"
        findings: list[tuple[str, int, str, str, bool]] = []
        env_files: list[str] = []
        key_files: list[str] = []
        files_scanned = 0

        for path in self.walk_files(CONTENT_SKIP_DIRS):
            rel = self.rel(path)
            name = path.name
            lower = name.lower()
            suffix = path.suffix.lower()

            if lower == ".env" or (
                lower.startswith(".env.") and lower not in ENV_EXAMPLE_NAMES
            ):
                env_files.append(rel)
            is_example_env = lower in ENV_EXAMPLE_NAMES
            if lower in HARD_KEY_NAMES:
                key_files.append(rel)
                findings.append((rel, 0, "key-material-file", "private key file", True))
                continue
            if suffix in HARD_KEY_SUFFIXES:
                key_files.append(rel)
                findings.append((rel, 0, "key-material-file", "key/keystore file", True))
                continue
            if suffix == ".pem":
                head = self.read_text(path, 8192) or ""
                if "PRIVATE KEY" in head:
                    key_files.append(rel)
                    findings.append(
                        (rel, 0, "key-material-file", "PEM private key", True)
                    )
                elif "CERTIFICATE" in head or "PUBLIC KEY" in head:
                    findings.append(
                        (
                            rel,
                            0,
                            "public-key-material",
                            "public certificate/key; verify intent",
                            False,
                        )
                    )
                else:
                    findings.append(
                        (
                            rel,
                            0,
                            "pem-unclassified",
                            "unclassified PEM file; verify it is not a private key",
                            False,
                        )
                    )
                continue

            text = self.read_text(path)
            if text is None:
                continue
            files_scanned += 1
            for lineno, line in enumerate(text.splitlines(), 1):
                if len(line) > 4000:
                    line = line[:4000]
                for rule, pattern in SECRET_PATTERNS:
                    match = pattern.search(line)
                    if not match:
                        continue
                    value = match.group(0)
                    if rule != "private-key-block" and is_placeholder(
                        value, line, allow_env_name=False
                    ):
                        continue
                    if rule == "db-credential-url" and is_url_placeholder(value):
                        continue
                    findings.append(
                        (rel, lineno, rule, mask_secret(value), True)
                    )
                generic = GENERIC_SECRET.search(line)
                if (
                    generic
                    and not is_example_env
                    and not is_placeholder(
                        generic.group("val"),
                        line,
                        allow_env_name=(generic.group("q") == ""),
                    )
                ):
                    findings.append(
                        (
                            rel,
                            lineno,
                            "generic-secret-assignment",
                            f"{generic.group(1)}={mask_secret(generic.group('val'))}",
                            True,
                        )
                    )

        seen: set[tuple[str, int, str]] = set()
        unique: list[tuple[str, int, str, str, bool]] = []
        for finding in findings:
            key = (finding[0], finding[1], finding[2])
            if key not in seen:
                seen.add(key)
                unique.append(finding)
        unique.sort(key=lambda item: (item[0], item[1], item[2]))

        hard_findings = [item for item in unique if item[4]]
        soft_findings = [item for item in unique if not item[4]]
        evidence = [
            f"{rel}:{lineno} [{rule}] {detail}"
            for rel, lineno, rule, detail, _ in unique[:25]
        ]
        if env_files:
            evidence.insert(0, "environment files: " + ", ".join(sorted(env_files)))
        if key_files:
            evidence.insert(0, "key material files: " + ", ".join(sorted(key_files)))

        if hard_findings or env_files:
            if len(unique) > 25:
                evidence.append(f"... (+{len(unique) - 25} more findings)")
            self.add(
                category,
                "secret-scan",
                FAIL,
                f"Potential secrets found ({len(hard_findings)} hard finding(s), {len(env_files)} .env file(s)).",
                evidence,
                "Remove secrets from the working tree and from Git history, rotate "
                "any exposed credential, and use environment variables or a secret "
                "manager. Examples/placeholders are excluded, but always verify.",
            )
        elif soft_findings:
            self.add(
                category,
                "secret-scan",
                WARN,
                "No hard-coded secrets found, but key-like material needs review.",
                evidence,
                "Verify that committed certificate/public-key material is intended "
                "and contains no private key.",
            )
        else:
            self.add(
                category,
                "secret-scan",
                PASS,
                "No API keys, tokens, private keys, .env files, or personal paths matched.",
                [
                    f"{files_scanned} text files scanned",
                    ".git/ and publish_gate/ excluded; binary files skipped",
                ],
            )

    # ------------------------------------------------------- large & artifacts

    def check_large_files(self) -> None:
        category = "Large files & build artifacts"
        tracked = self.tracked_files()
        huge: list[str] = []
        over_50: list[str] = []
        over_5: list[str] = []

        for path in self.walk_files(SKIP_DIRS_ALWAYS):
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if size < 5 * MIB:
                continue
            rel = self.rel(path)
            if tracked is None:
                state = "git status unknown"
            else:
                state = "tracked" if rel in tracked else "untracked"
            entry = f"{human_size(size)} — {rel} ({state})"
            if size >= 100 * MIB:
                huge.append(entry)
            elif size >= 50 * MIB:
                over_50.append(entry)
            else:
                over_5.append(entry)

        evidence = huge + over_50 + over_5
        if huge:
            self.add(
                category,
                "size-thresholds",
                FAIL,
                f"{len(huge)} file(s) exceed GitHub's 100 MiB hard limit.",
                evidence[:25],
                "Remove these files from Git history before pushing. GitHub rejects "
                "blobs >= 100 MiB; use release assets or Git LFS only for binaries "
                "that must be versioned.",
            )
        elif over_50 or over_5:
            count = len(over_50) + len(over_5)
            self.add(
                category,
                "size-thresholds",
                WARN,
                f"{count} file(s) are 5 MiB or larger ({len(over_50)} at/above the 50 MiB warning line).",
                evidence[:25],
                "Review whether these files belong in Git. GitHub warns above 50 MiB "
                "and rejects above 100 MiB. Prefer release/Hugging Face assets or "
                "documented Git LFS; note that LFS adds clone cost and quotas.",
            )
        else:
            self.add(
                category,
                "size-thresholds",
                PASS,
                "No file is 5 MiB or larger.",
                ["scanned working tree (excluding .git/)"],
            )

        artifacts: list[tuple[str, str, bool, bool | None]] = []
        ignored_count = 0
        for path in self.walk_files(SKIP_DIRS_ALWAYS):
            rel = self.rel(path)
            reason = looks_like_artifact(rel)
            if not reason:
                continue
            is_tracked = bool(tracked and rel in tracked)
            ignored = self.is_ignored(rel)
            if ignored and not is_tracked:
                ignored_count += 1
                continue
            artifacts.append((rel, reason, is_tracked, ignored))

        tracked_artifacts = [item for item in artifacts if item[2]]
        loose_artifacts = [item for item in artifacts if not item[2]]
        artifact_evidence = [
            f"{rel} — {reason}"
            + (" [tracked]" if is_tracked else " [untracked, not ignored]")
            for rel, reason, is_tracked, _ in artifacts[:25]
        ]
        if ignored_count:
            artifact_evidence.append(
                f"{ignored_count} ignored build artifact(s) present in the working tree (not publishable)"
            )
        if tracked_artifacts:
            self.add(
                category,
                "artifact-scan",
                FAIL,
                f"{len(tracked_artifacts)} build artifact(s) are tracked by Git.",
                artifact_evidence,
                "Remove tracked artifacts with `git rm --cached` and commit the "
                "removal. Add matching .gitignore rules; do not rewrite history "
                "without coordinating with the team."
                + self.scaffold_note("gitignore.append", ".gitignore"),
            )
        elif loose_artifacts:
            self.add(
                category,
                "artifact-scan",
                WARN,
                f"{len(loose_artifacts)} untracked build artifact(s) are not ignored.",
                artifact_evidence,
                "Delete the artifacts or add them to .gitignore before `git add .`."
                + self.scaffold_note("gitignore.append", ".gitignore"),
            )
        else:
            self.add(
                category,
                "artifact-scan",
                PASS,
                "No tracked build artifacts found.",
                artifact_evidence or ["checked build/, obj_dir/, *.o, *.so, *.a, waveforms, archives"],
            )

        gitignore = self.p(".gitignore")
        if not gitignore.is_file():
            self.add(
                category,
                "gitignore-coverage",
                FAIL,
                ".gitignore is missing.",
                ["expected file: .gitignore"],
                "Add .gitignore rules for build outputs, waveforms, archives, and .env files."
                + self.scaffold_note("gitignore.append", ".gitignore"),
            )
            return
        lines = []
        for raw in (self.read_text(gitignore) or "").splitlines():
            line = raw.strip()
            if line and not line.startswith("#"):
                lines.append(line)
        missing = [
            pattern
            for pattern, matcher in REQUIRED_GITIGNORE_PATTERNS
            if not any(matcher(line) for line in lines)
        ]
        if missing:
            self.add(
                category,
                "gitignore-coverage",
                WARN,
                f".gitignore lacks generic coverage for {len(missing)} artifact/secret pattern(s).",
                [
                    f"file={self.rel(gitignore)}",
                    "missing generic pattern(s): " + ", ".join(missing),
                    "Scoped rules may still cover current paths; add generic rules "
                    "so new prototype directories cannot slip through.",
                ],
                "Add the missing patterns (for example build/, obj_dir/, *.zip, "
                "*.whl, *.ko, .env) without deleting existing scoped rules."
                + self.scaffold_note("gitignore.append", ".gitignore"),
            )
        else:
            self.add(
                category,
                "gitignore-coverage",
                PASS,
                ".gitignore covers the required generic build/secret patterns.",
                [f"file={self.rel(gitignore)}", f"{len(lines)} rule(s) checked"],
            )

    # --------------------------------------------------------------- community

    def check_community(self) -> None:
        category = "GitHub community standards"
        readme_candidates = [
            "README.md",
            "README.rst",
            "README.txt",
            "README",
        ]
        readme = next(
            (self.p(name) for name in readme_candidates if self.p(name).is_file()),
            None,
        )
        if readme is None:
            self.add(
                category,
                "readme",
                FAIL,
                "README is missing.",
                ["expected one of: " + ", ".join(readme_candidates)],
                "Add a README covering purpose, build/test commands, supported "
                "hardware, and license pointer.",
            )
        elif readme.stat().st_size == 0:
            self.add(
                category,
                "readme",
                FAIL,
                "README exists but is empty.",
                [self.rel(readme)],
                "Document the project before publishing.",
            )
        else:
            first_line = next(
                (
                    line.strip()
                    for line in (self.read_text(readme, 100_000) or "").splitlines()
                    if line.strip()
                ),
                "",
            )
            self.add(
                category,
                "readme",
                PASS,
                "README is present and non-empty.",
                [
                    f"file={self.rel(readme)}",
                    f"size={readme.stat().st_size} bytes",
                    f"first line={first_line[:160]}",
                ],
            )

        community_files = [
            (
                "contributing",
                ["CONTRIBUTING.md", "CONTRIBUTING.rst", "CONTRIBUTING.txt", "CONTRIBUTING"],
                "CONTRIBUTING guide",
            ),
            (
                "security",
                ["SECURITY.md", "SECURITY.rst", "SECURITY.txt", "SECURITY"],
                "security policy",
            ),
            (
                "code-of-conduct",
                [
                    "CODE_OF_CONDUCT.md",
                    "CODE_OF_CONDUCT.rst",
                    "CODE_OF_CONDUCT.txt",
                    "CODE-OF-CONDUCT.md",
                ],
                "code of conduct",
            ),
        ]
        for check, candidates, label in community_files:
            found = next(
                (self.p(name) for name in candidates if self.p(name).is_file()), None
            )
            if found:
                self.add(
                    category,
                    check,
                    PASS,
                    f"{label.capitalize()} is present.",
                    [self.rel(found)],
                )
            else:
                hint = ""
                if check == "code-of-conduct":
                    hint = self.scaffold_note(
                        "github/CODE_OF_CONDUCT.md", "CODE_OF_CONDUCT.md"
                    )
                self.add(
                    category,
                    check,
                    self.community_status(),
                    f"{label.capitalize()} is missing.",
                    ["expected one of: " + ", ".join(candidates)],
                    f"Add {candidates[0]}. GitHub surfaces these files in the "
                    "community health profile and in the security tab." + hint,
                )

        issue_dir = self.p(".github", "ISSUE_TEMPLATE")
        issue_files = (
            sorted(
                path
                for path in issue_dir.iterdir()
                if path.is_file() and path.suffix.lower() in {".md", ".yml", ".yaml"}
            )
            if issue_dir.is_dir()
            else []
        )
        issue_file = self.p(".github", "ISSUE_TEMPLATE.md")
        if issue_files or issue_file.is_file():
            evidence = [self.rel(path) for path in issue_files]
            if issue_file.is_file():
                evidence.append(self.rel(issue_file))
            self.add(
                category,
                "issue-templates",
                PASS,
                "Issue template(s) are present.",
                evidence,
            )
        else:
            self.add(
                category,
                "issue-templates",
                self.community_status(),
                "No issue templates found.",
                ["expected .github/ISSUE_TEMPLATE/*.yml or .github/ISSUE_TEMPLATE.md"],
                "Add bug/feature/hardware issue templates so reports include "
                "reproduction, board, toolchain, and log details."
                + self.scaffold_note(
                    "github/ISSUE_TEMPLATE", ".github/ISSUE_TEMPLATE/"
                ),
            )

        pr_candidates = [
            self.p(".github", "PULL_REQUEST_TEMPLATE.md"),
            self.p(".github", "pull_request_template.md"),
            self.p("docs", "PULL_REQUEST_TEMPLATE.md"),
            self.p("PULL_REQUEST_TEMPLATE.md"),
        ]
        pr_template = next((path for path in pr_candidates if path.is_file()), None)
        if pr_template:
            self.add(
                category,
                "pr-template",
                PASS,
                "Pull request template is present.",
                [self.rel(pr_template)],
            )
        else:
            self.add(
                category,
                "pr-template",
                self.community_status(),
                "No pull request template found.",
                ["expected .github/PULL_REQUEST_TEMPLATE.md"],
                "Add a PR template with test commands, hardware/toolchain notes, "
                "license confirmation, and a no-secrets checklist."
                + self.scaffold_note(
                    "github/PULL_REQUEST_TEMPLATE.md",
                    ".github/PULL_REQUEST_TEMPLATE.md",
                ),
            )

    # -------------------------------------------------------------- test gate

    def check_tests(self) -> None:
        category = "Test gate"
        if self.skip_tests:
            self.add(
                category,
                "test-gate",
                SKIP,
                "All prototype tests were disabled with --skip-tests; this is not a test pass.",
                ["--skip-tests supplied"],
                "Do not use --skip-tests for a release gate.",
            )
            return

        self.check_rtl_tests(category)
        self.check_compiler_tests(category)

    def check_rtl_tests(self, category: str) -> None:
        present: list[str] = []
        for name in RTL_PROTOTYPES:
            if not self.p(name).is_dir():
                self.add(
                    category,
                    name,
                    FAIL if self.require_prototypes else SKIP,
                    f"{name}/ is not present; RTL lint/test were not executed.",
                    [f"expected directory: {name}/"],
                    "Run the gate on the branch containing "
                    f"{name}/ before publishing. Use --require-prototypes to make "
                    "absence fatal.",
                )
                continue
            present.append(name)
        if not present:
            return
        if not self.check_rtl_toolchain(category):
            return
        for name in present:
            self.check_rtl_prototype(name, category)

    def check_rtl_toolchain(self, category: str) -> bool:
        missing_tools = []
        if not shutil.which("make"):
            missing_tools.append("make")
        verilator = shutil.which("verilator")
        if not verilator:
            missing_tools.append("verilator >= 5.026")
        if missing_tools:
            self.add(
                category,
                "rtl-toolchain",
                FAIL,
                "Required RTL tool(s) are missing; tests were not run.",
                ["missing: " + ", ".join(missing_tools)],
                "Install GNU Make and Verilator >= 5.026 (CI uses 5.054). A missing "
                "tool is a gate failure, not a skip.",
            )
            return False

        rc, out, _ = self.run(["verilator", "--version"], timeout=30)
        version_text = out.strip()
        match = re.search(r"Verilator\s+(\d+)\.(\d+)", version_text)
        if rc != 0 or not match:
            self.add(
                category,
                "rtl-toolchain",
                FAIL,
                "Could not determine the Verilator version.",
                tail_lines(version_text or "(no output)"),
                "Install Verilator >= 5.026 and ensure `verilator --version` works.",
            )
            return False
        version = (int(match.group(1)), int(match.group(2)))
        if version < (5, 26):
            self.add(
                category,
                "rtl-toolchain",
                FAIL,
                f"Verilator {version[0]}.{version[1]} is older than the required 5.026.",
                [f"verilator --version → {version_text}"],
                "Upgrade Verilator to >= 5.026 (the repository CI uses 5.054).",
            )
            return False
        self.add(
            category,
            "rtl-toolchain",
            PASS,
            f"Verilator {version[0]}.{version[1]} and make are available.",
            [
                f"verilator --version → {version_text}",
                "applies to: " + ", ".join(RTL_PROTOTYPES),
            ],
        )
        return True

    def check_rtl_prototype(self, name: str, category: str) -> None:
        proto = self.p(name)
        makefile = proto / "Makefile"
        if not makefile.is_file():
            self.add(
                category,
                name,
                FAIL if self.require_prototypes else WARN,
                f"{name}/ exists but has no Makefile; lint/test cannot run.",
                [f"missing: {self.rel(makefile)}"],
                "Add Makefile targets `lint` and `test` (and wire Verilator) so the "
                "gate can execute them.",
            )
            return

        for target in ("lint", "test"):
            cmd = ["make", target]
            rc, out, duration = self.run(cmd, cwd=proto)
            evidence = [
                f"$ {self.command_string(cmd)} (cwd={self.rel(proto)}, exit={rc}, {duration:.1f}s)"
            ] + tail_lines(out)
            if rc == 0:
                self.add(
                    category,
                    f"{name}-{target}",
                    PASS,
                    f"make {target} passed.",
                    evidence,
                )
            else:
                self.add(
                    category,
                    f"{name}-{target}",
                    FAIL,
                    f"make {target} failed with exit code {rc}.",
                    evidence,
                    f"Fix the {target} failure before publishing; rerun `make -C "
                    f"{name} {target}` locally.",
                )

    def check_compiler_tests(self, category: str) -> None:
        for name in COMPILER_PROTOTYPES:
            self.check_compiler_prototype(name, category)

    def check_compiler_prototype(self, name: str, category: str) -> None:
        proto = self.p(name)
        if not proto.is_dir():
            status = FAIL if self.require_prototypes else SKIP
            self.add(
                category,
                name,
                status,
                f"{name}/ is not present; Python tests were not executed.",
                [f"expected directory: {name}/"],
                "Run the gate on the branch containing "
                f"{name}/ before "
                "publishing. Use --require-prototypes to make absence fatal.",
            )
            return

        test_files = [
            path
            for path in proto.rglob("*.py")
            if path.is_file()
            and (path.name.startswith("test_") or path.name.endswith("_test.py"))
        ]
        if not test_files:
            self.add(
                category,
                name,
                WARN,
                f"{name}/ contains no test_*.py / *_test.py files.",
                [self.rel(proto)],
                "Add unit tests before publishing; otherwise this check is a "
                "coverage gap, not a pass.",
            )
            return

        rc, _, _ = self.run(
            [sys.executable, "-B", "-m", "pytest", "--version"], timeout=60
        )
        env = {"PYTHONPATH": str(proto)}
        if rc == 0:
            runner = "pytest"
            cmd = [sys.executable, "-B", "-m", "pytest", "-q"]
        else:
            runner = "unittest"
            cmd = [
                sys.executable,
                "-B",
                "-m",
                "unittest",
                "discover",
                "-s",
                ".",
                "-t",
                ".",
            ]

        rc, out, duration = self.run(cmd, cwd=proto, extra_env=env)
        display_cmd = (
            "python -m pytest -q"
            if runner == "pytest"
            else "python -m unittest discover -s . -t ."
        )
        evidence = [
            f"$ {display_cmd} (runner={runner}, cwd={self.rel(proto)}, exit={rc}, {duration:.1f}s)",
            f"test files: {len(test_files)}",
        ] + tail_lines(out)

        if rc != 0:
            self.add(
                category,
                name,
                FAIL,
                f"Python test suite failed with exit code {rc}.",
                evidence,
                "Fix the failing tests. Install pytest for pytest-style suites; the "
                "gate falls back to unittest discovery when pytest is absent.",
            )
        elif runner == "unittest" and re.search(r"Ran 0 tests", out):
            self.add(
                category,
                name,
                FAIL,
                "Test files exist but unittest discovered 0 tests.",
                evidence,
                "Install pytest or make the tests unittest-importable. Zero tests "
                "must not be reported as success.",
            )
        else:
            self.add(
                category,
                name,
                PASS,
                f"Python tests passed via {runner}.",
                evidence,
            )

    # ------------------------------------------------------------- git hygiene

    def check_git(self) -> None:
        category = "Git hygiene"
        if not self.is_git_repo():
            self.add(
                category,
                "git-repository",
                SKIP,
                "Target is not a Git work tree; git checks skipped.",
                [str(self.root)],
                "Run the gate against a real checkout for git hygiene coverage.",
            )
            return

        rc, out, _ = self.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], timeout=30)
        branch = out.strip() if rc == 0 else "unknown"
        rc, out, _ = self.run(["git", "remote", "-v"], timeout=30)
        remote_lines = [line.strip() for line in out.splitlines() if line.strip()]
        status = WARN if branch in {"HEAD", "unknown"} else PASS
        self.add(
            category,
            "branch-remote",
            status,
            f"Current branch: {branch}; {len(remote_lines)} remote line(s) configured (report only).",
            [f"branch={branch}"] + (remote_lines[:10] or ["(no remotes configured)"]),
            "Verify the remote points at your fork, not the upstream project. The "
            "gate never pushes; detached HEAD should be resolved onto a branch.",
        )

        rc, out, _ = self.run(
            ["git", "status", "--porcelain", "--untracked-files=all"], timeout=120
        )
        status_lines = [line for line in out.splitlines() if line.strip()]
        untracked_artifacts = [
            line[3:]
            for line in status_lines
            if line.startswith("??") and looks_like_artifact(line[3:])
        ]
        if rc != 0:
            self.add(
                category,
                "worktree-status",
                WARN,
                "git status failed; working tree state unknown.",
                tail_lines(out),
                "Run `git status` manually before publishing.",
            )
        elif untracked_artifacts:
            self.add(
                category,
                "worktree-status",
                WARN,
                f"{len(untracked_artifacts)} untracked build artifact(s) are present.",
                untracked_artifacts[:25],
                "Remove them or add them to .gitignore; never use `git add .` blindly.",
            )
        elif status_lines:
            self.add(
                category,
                "worktree-status",
                WARN,
                f"Working tree has {len(status_lines)} uncommitted or untracked path(s).",
                [line[:200] for line in status_lines[:20]],
                "Commit intentional changes before publishing. Untracked files will "
                "not be in the published commit.",
            )
        else:
            self.add(
                category,
                "worktree-status",
                PASS,
                "Working tree is clean.",
                ["git status --porcelain → (empty)"],
            )

        for label, cmd in (
            ("diff-check", ["git", "diff", "--check"]),
            ("diff-check-staged", ["git", "diff", "--cached", "--check"]),
        ):
            rc, out, _ = self.run(cmd, timeout=120)
            if rc == 0:
                self.add(
                    category,
                    label,
                    PASS,
                    f"{self.command_string(cmd)} found no whitespace errors.",
                    [f"exit={rc}"],
                )
            elif rc == 1:
                self.add(
                    category,
                    label,
                    WARN,
                    f"{self.command_string(cmd)} reported whitespace errors.",
                    tail_lines(out),
                    "Fix trailing whitespace/conflict markers before publishing.",
                )
            else:
                self.add(
                    category,
                    label,
                    WARN,
                    f"{self.command_string(cmd)} could not complete.",
                    tail_lines(out),
                    "Inspect the git error manually.",
                )

    # ---------------------------------------------------------- GitHub Actions

    def yaml_check(self, path: Path) -> tuple[bool, str, list[str]]:
        text = self.read_text(path)
        if text is None:
            return False, "unreadable", ["file is not valid UTF-8 text"]
        try:
            import yaml  # type: ignore
        except ImportError:
            return self.text_yaml_check(text)
        try:
            data = yaml.safe_load(text)
        except Exception as exc:  # PyYAML raises several parser types
            return False, "PyYAML safe_load", [f"YAML parse error: {exc}"]
        errors: list[str] = []
        if not isinstance(data, dict):
            errors.append("top-level YAML document is not a mapping")
        else:
            keys = set(data.keys())
            if "on" not in keys and True not in keys:
                errors.append("missing top-level `on:` trigger")
            if "jobs" not in keys:
                errors.append("missing top-level `jobs:`")
            jobs = data.get("jobs")
            if not isinstance(jobs, dict) or not jobs:
                errors.append("`jobs:` must be a non-empty mapping")
        return not errors, "PyYAML safe_load", errors

    def text_yaml_check(self, text: str) -> tuple[bool, str, list[str]]:
        mode = "text-level structural check (PyYAML not installed)"
        errors: list[str] = []
        if not text.strip():
            return False, mode, ["file is empty"]

        lines = text.splitlines()
        top_keys: list[str] = []
        for lineno, line in enumerate(lines, 1):
            if re.match(r"^[ \t]*\t", line):
                errors.append(f"line {lineno}: tab used for indentation")
            match = re.match(r"^([A-Za-z0-9_.-]+)\s*:", line)
            if match:
                top_keys.append(match.group(1))

        for key in sorted(set(top_keys)):
            if top_keys.count(key) > 1:
                errors.append(f"duplicate top-level key: {key}")
        if "on" not in top_keys:
            errors.append("missing top-level `on:` trigger")
        if "jobs" not in top_keys:
            errors.append("missing top-level `jobs:`")
        elif not any(
            line.startswith((" ", "\t")) and line.strip() and not line.lstrip().startswith("#")
            for line in lines[lines.index(next(l for l in lines if l.startswith("jobs:"))) + 1 :]
        ):
            errors.append("`jobs:` has no indented content")

        stack: list[str] = []
        quote: str | None = None
        for lineno, line in enumerate(lines, 1):
            for char in line:
                if quote:
                    if char == quote:
                        quote = None
                    continue
                if char in {"'", '"'}:
                    quote = char
                    continue
                if char == "#":
                    break
                if char in "[{":
                    stack.append(char)
                elif char in "]}":
                    if not stack or {"[": "]", "{": "}"}[stack[-1]] != char:
                        errors.append(f"line {lineno}: unbalanced bracket `{char}`")
                        stack.clear()
                        break
                    stack.pop()
        if stack:
            errors.append("unbalanced brackets at end of file")
        return not errors, mode, errors

    def check_actions(self) -> None:
        category = "GitHub Actions"
        workflow_dir = self.p(".github", "workflows")
        workflows = (
            sorted(
                path
                for path in workflow_dir.iterdir()
                if path.is_file() and path.suffix.lower() in {".yml", ".yaml"}
            )
            if workflow_dir.is_dir()
            else []
        )
        if not workflows:
            self.add(
                category,
                "workflows",
                WARN,
                "No workflow files found under .github/workflows/.",
                ["expected: .github/workflows/*.yml"],
                "Add CI. A gate + RTL workflow template is provided at "
                "publish_gate/github/isa_v01_gate.yml; copy it into .github/workflows/ "
                "after review.",
            )
        for workflow in workflows:
            ok, mode, errors = self.yaml_check(workflow)
            text = self.read_text(workflow) or ""
            if ok:
                self.add(
                    category,
                    f"workflow:{self.rel(workflow)}",
                    PASS,
                    f"Workflow structure looks valid ({mode}).",
                    [self.rel(workflow)],
                )
            else:
                self.add(
                    category,
                    f"workflow:{self.rel(workflow)}",
                    FAIL,
                    f"Workflow YAML check failed ({mode}).",
                    errors[:20],
                    "Fix the YAML before pushing; invalid workflows do not run.",
                )
            if not re.search(r"^permissions\s*:", text, re.MULTILINE):
                self.add(
                    category,
                    f"workflow-permissions:{self.rel(workflow)}",
                    WARN,
                    "Workflow has no top-level `permissions:` block.",
                    [self.rel(workflow)],
                    "Declare least-privilege permissions (usually `contents: read`). "
                    "The existing CI only checks out and tests code; it does not need "
                    "write access."
                    + self.scaffold_note(
                        "github/ci_permissions.patch",
                        ".github/workflows/ci.yml",
                    ),
                )
            elif re.search(r"^permissions\s*:\s*write-all\s*$", text, re.MULTILINE):
                self.add(
                    category,
                    f"workflow-permissions:{self.rel(workflow)}",
                    WARN,
                    "Workflow requests `permissions: write-all`.",
                    [self.rel(workflow)],
                    "Reduce to the minimum required permissions.",
                )
            else:
                self.add(
                    category,
                    f"workflow-permissions:{self.rel(workflow)}",
                    PASS,
                    "Workflow declares explicit permissions.",
                    [self.rel(workflow)],
                )

        template = self.p("publish_gate", "github", "isa_v01_gate.yml")
        if template.is_file():
            ok, mode, errors = self.yaml_check(template)
            if ok:
                self.add(
                    category,
                    "template:isa_v01_gate.yml",
                    PASS,
                    f"Workflow template is structurally valid ({mode}).",
                    [self.rel(template)],
                )
            else:
                self.add(
                    category,
                    "template:isa_v01_gate.yml",
                    FAIL,
                    f"Workflow template failed its YAML check ({mode}).",
                    errors[:20],
                    "Fix publish_gate/github/isa_v01_gate.yml.",
                )
        else:
            self.add(
                category,
                "template:isa_v01_gate.yml",
                WARN,
                "Workflow template is missing.",
                ["expected: publish_gate/github/isa_v01_gate.yml"],
                "Restore the template or point users at an existing workflow.",
            )

    # -------------------------------------------------------------------- run

    def run_all(self) -> None:
        self.collect_environment()
        self.check_license()
        self.check_secrets()
        self.check_large_files()
        self.check_community()
        self.check_tests()
        self.check_git()
        self.check_actions()

    def has_failures(self) -> bool:
        return any(result.status == FAIL for result in self.results)

    def counts(self) -> dict[str, int]:
        return {
            status: sum(1 for result in self.results if result.status == status)
            for status in (PASS, WARN, FAIL, SKIP)
        }

    def overall_label(self, exit_code: int) -> str:
        counts = self.counts()
        if exit_code != 0:
            return "FAIL"
        if counts[WARN]:
            return "PASS WITH WARNINGS"
        if counts[SKIP]:
            return "PASS (WITH SKIPPED CHECKS)"
        return "PASS"

    def write_report(self, report_path: Path, exit_code: int) -> None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        counts = self.counts()
        label = self.overall_label(exit_code)
        timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")

        lines: list[str] = [
            "# OpenNPU publish gate report",
            "",
            f"**Result: {label}** · exit code `{exit_code}`",
            "",
            "| Field | Value |",
            "| :--- | :--- |",
            f"| Target root | {md_code(str(self.root))} |",
            f"| Generated | {md_code(timestamp)} |",
            f"| Gate version | {md_code(GATE_VERSION)} |",
            f"| Strict mode | {'yes (community warnings are failures)' if self.strict else 'no'} |",
            f"| Prototype requirement | {'required' if self.require_prototypes else 'optional'} |",
            f"| Tests | {'skipped by flag' if self.skip_tests else 'enabled'} |",
            "",
            "## Summary",
            "",
            "| Status | Count | Meaning |",
            "| :--- | ---: | :--- |",
            f"| PASS | {counts[PASS]} | Check executed and matched expectations. |",
            f"| WARN | {counts[WARN]} | Not blocking, but review before publishing. |",
            f"| FAIL | {counts[FAIL]} | Blocking; exit code is 1. |",
            f"| SKIP | {counts[SKIP]} | Not executed; **not** a pass. |",
            "",
        ]

        if counts[SKIP]:
            lines.extend(
                [
                    f"> **Scope note:** {counts[SKIP]} check(s) were skipped. A green "
                    "result only covers checks that actually ran. For a final release "
                    "gate, run with `--require-prototypes` where the ISA prototype "
                    "directories (" + ", ".join(f"`{name}/`" for name in PROTOTYPES) + ") "
                    "exist.",
                    "",
                ]
            )

        failures = [result for result in self.results if result.status == FAIL]
        if failures:
            lines.extend(["## Blocking failures", ""])
            for result in failures:
                lines.append(
                    f"- `{result.category}` / `{result.check}` — {result.summary}"
                )
            lines.append("")

        categories = []
        for result in self.results:
            if result.category not in categories:
                categories.append(result.category)

        lines.extend(["## Checks by category", ""])
        for category in categories:
            lines.extend([f"### {category}", ""])
            for result in (item for item in self.results if item.category == category):
                lines.append(
                    f"- **{result.status}** `{result.check}` — {result.summary}"
                )
                for evidence in result.evidence[:25]:
                    lines.append(f"  - Evidence: {md_code(evidence)}")
                if len(result.evidence) > 25:
                    lines.append(
                        f"  - Evidence: {md_code(f'... (+{len(result.evidence) - 25} more)')}"
                    )
                if result.fix:
                    lines.append(f"  - Fix: {result.fix}")
            lines.append("")

        lines.extend(
            [
                "## Environment",
                "",
                "| Tool | Version / state |",
                "| :--- | :--- |",
            ]
        )
        for key, value in self._env.items():
            lines.append(f"| {key} | {md_code(value)} |")
        lines.extend(
            [
                "",
                "## Green definition",
                "",
                "- **Green for this run:** exit code `0` and no `FAIL` row. `WARN` "
                "rows are advisory; `SKIP` rows are not coverage.",
                "- **Green for release:** no `FAIL`, no unexpected `SKIP` for any "
                "prototype directory ("
                + ", ".join(f"`{name}/`" for name in PROTOTYPES)
                + "), and all warnings reviewed. "
                "Use `--require-prototypes` so a missing prototype cannot pass.",
                "- **Strict:** `--strict` turns missing community-standard files "
                "(CONTRIBUTING, SECURITY, CODE_OF_CONDUCT, issue/PR templates) into "
                "failures.",
                "",
                "## Scope and limitations",
                "",
                "- No network access, no GitHub API calls, no push, no tag, and no "
                "repository modification. The only write is this report.",
                "- Secret detection is pattern-based. It masks matched values and "
                "excludes obvious placeholders, but a clean result is not proof that "
                "the tree contains no secrets.",
                "- Files under `.git/` and this tool's own `publish_gate/` directory "
                "are excluded from content scanning; binary files are skipped.",
                "- YAML validation uses PyYAML when available; otherwise it performs "
                "a text-level structural check (tabs, top-level keys, duplicates, "
                "brackets) and says so.",
                "- License detection reads the repository's actual license text and "
                "reports what it finds. It is **not legal advice** and does not "
                "validate license compatibility.",
                "",
                "GitHub limits referenced by this gate: files above **50 MiB** trigger "
                "a warning, files at or above **100 MiB** are rejected, and Git "
                "history should stay small (prefer release assets or documented Git "
                "LFS for binaries).",
                "",
            ]
        )
        report_path.write_text("\n".join(lines), encoding="utf-8")

    def print_summary(self, report_path: Path, exit_code: int, quiet: bool) -> None:
        if not quiet:
            for result in self.results:
                print(f"[{result.status}] {result.category} / {result.check}: {result.summary}")
                if result.status in {FAIL, WARN}:
                    for evidence in result.evidence[:5]:
                        print(f"       - {evidence}")
                    if result.fix:
                        print(f"       fix: {result.fix}")
        counts = self.counts()
        label = self.overall_label(exit_code)
        print(
            f"\nSummary: PASS={counts[PASS]} WARN={counts[WARN]} "
            f"FAIL={counts[FAIL]} SKIP={counts[SKIP]}"
        )
        print(f"Result: {label} (exit {exit_code})")
        print(f"Report: {report_path}")
        if counts[SKIP]:
            print(
                "Note: SKIPPED checks are not passes. Use --require-prototypes for "
                "the final release gate."
            )


def default_report_path(root: Path) -> Path:
    if root == REPO_ROOT:
        return GATE_DIR / "GATE_REPORT.md"
    candidate = root / "publish_gate"
    if candidate.is_dir():
        return candidate / "GATE_REPORT.md"
    return root / "GATE_REPORT.md"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="prepublish_gate",
        description="Read-only GitHub pre-publish gate for the OpenNPU repository.",
    )
    parser.add_argument(
        "root",
        nargs="?",
        default=str(REPO_ROOT),
        help="directory to inspect (default: repository root)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="turn missing community-standard files into failures",
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="skip the ISA prototype tests (never a test pass)",
    )
    parser.add_argument(
        "--require-prototypes",
        action="store_true",
        help="fail when any ISA prototype directory is absent",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="report path (default: <root>/publish_gate/GATE_REPORT.md)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=900,
        help="per-command timeout in seconds (default: 900)",
    )
    parser.add_argument("--quiet", action="store_true", help="only print the summary")
    parser.add_argument("--version", action="version", version=f"%(prog)s {GATE_VERSION}")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        print(f"error: target directory does not exist: {root}", file=sys.stderr)
        return 2
    report_path = (
        Path(args.report).expanduser().resolve()
        if args.report
        else default_report_path(root)
    )
    gate = Gate(
        root,
        strict=args.strict,
        skip_tests=args.skip_tests,
        require_prototypes=args.require_prototypes,
        timeout=args.timeout,
    )
    gate.run_all()
    exit_code = 1 if gate.has_failures() else 0
    try:
        gate.write_report(report_path, exit_code)
    except OSError as exc:
        print(f"error: cannot write report {report_path}: {exc}", file=sys.stderr)
        return 1
    gate.print_summary(report_path, exit_code, args.quiet)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
