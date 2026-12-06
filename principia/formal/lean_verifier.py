"""
principia.formal.lean_verifier
==============================
Deterministic `Lean 4` certificate generator, compiler wrapper, strict kernel axiom auditor,
and SHA-256 statement-locked Proof-Repair gate (modeled after `FormalGen`, Marom & Buehler 2026).

Checks enforced on every candidate `CompositionDiagram`:
  1. 6D SI Dimensional Homogeneity (`Dim6`: `[m, kg, s, K, A, mol]` scaled by 2),
  2. Nonempty Domain Witness (`NonemptyDomain` proved by explicit state witness + `omega`/`decide`),
  3. Domain-Guard & Safe-Denominator Preservation (`∀ x, src.domain x → dst.domain (fn x)`),
  4. Categorical Wiring & Behavioral Gain Claim (`out_candidate(w) > out_parent(w)` or target threshold),
  5. Strict Kernel Axiom Audit (`#print axioms` parsed; ONLY `propext`, `Classical.choice`, `Quot.sound`
     permitted — any `sorryAx`, `sorry`, `admit`, `unsafe`, or user `axiom` fails immediately).
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

APPROVED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

FORBIDDEN_TOKENS_RE = re.compile(
    r"\b(sorry|admit|sorryAx|unsafe|implemented_by|extern)\b"
)
USER_AXIOM_RE = re.compile(r"^\s*axiom\s+", re.MULTILINE)


@dataclass
class LeanVerificationResult:
    accepted: bool
    statement_sha256: str
    certificate_code: str
    compiler_stdout: str
    compiler_stderr: str
    axioms_used: list[str] = field(default_factory=list)
    elapsed_ms: float = 0.0
    failure_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "statement_sha256": self.statement_sha256,
            "axioms_used": self.axioms_used,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "failure_reason": self.failure_reason,
            "compiler_stdout": self.compiler_stdout[:1200],
            "compiler_stderr": self.compiler_stderr[:1200],
        }


def find_lean_binaries() -> tuple[str | None, str | None]:
    """Locates `lean` and `lake` across macOS Homebrew, `~/.elan/bin`, and Linux SSH boxes."""
    extra_paths = [
        os.path.expanduser("~/.elan/bin"),
        "/opt/homebrew/bin",
        "/usr/local/bin",
    ]
    env_path = os.pathsep.join(extra_paths + [os.environ.get("PATH", "")])
    lean_bin = shutil.which("lean", path=env_path)
    lake_bin = shutil.which("lake", path=env_path)
    return lean_bin, lake_bin


def get_lean_project_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "lean"


def ensure_lean_kernel_built() -> bool:
    """Builds `lean/Principia.olean` once if missing; marks `.lake` Dropbox-ignored on macOS."""
    lean_dir = get_lean_project_dir()
    _, lake_bin = find_lean_binaries()
    if not lake_bin or not lean_dir.exists():
        return False

    olean_candidates = list((lean_dir / ".lake").glob("**/Principia.olean"))
    if olean_candidates:
        return True

    env = os.environ.copy()
    env["PATH"] = os.pathsep.join(
        [os.path.expanduser("~/.elan/bin"), "/opt/homebrew/bin", env.get("PATH", "")]
    )
    proc = subprocess.run(
        [lake_bin, "build"],
        cwd=str(lean_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    lake_cache = lean_dir / ".lake"
    if lake_cache.exists() and shutil.which("xattr"):
        subprocess.run(
            ["xattr", "-w", "com.dropbox.ignored", "1", str(lake_cache)],
            capture_output=True,
        )
    return proc.returncode == 0


def _strip_proof_slots_for_hash(lean_source: str) -> str:
    """Canonicalizes a Lean certificate by stripping `-- BEGIN_PROOF_k` ... `-- END_PROOF_k` bodies
    and optional `-- BEGIN_HELPERS` ... `-- END_HELPERS` blocks so theorem statements are locked."""
    s = re.sub(
        r"-- BEGIN_HELPERS.*?-- END_HELPERS",
        "-- HELPERS_SLOT",
        lean_source,
        flags=re.DOTALL,
    )
    s = re.sub(
        r"-- BEGIN_PROOF_(\w+).*?-- END_PROOF_\1",
        r"-- PROOF_SLOT_\1",
        s,
        flags=re.DOTALL,
    )
    return s.strip()


def compute_statement_hash(lean_source: str) -> str:
    canonical = _strip_proof_slots_for_hash(lean_source)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_axiom_audit(stdout: str) -> tuple[bool, list[str], str]:
    """Parses `#print axioms <decl>` lines emitted by Lean 4."""
    seen_axioms: set[str] = set()
    found_any_audit_line = False
    for line in stdout.splitlines():
        line_s = line.strip()
        if "does not depend on any axioms" in line_s:
            found_any_audit_line = True
            continue
        m = re.match(r"^'[^']+' depends on axioms:\s*\[(.*)\]$", line_s)
        if m:
            found_any_audit_line = True
            raw_list = [x.strip() for x in m.group(1).split(",") if x.strip()]
            seen_axioms.update(raw_list)

    if not found_any_audit_line:
        return False, [], "Missing `#print axioms` kernel audit output."

    unapproved = sorted(seen_axioms - APPROVED_AXIOMS)
    if unapproved:
        return False, sorted(seen_axioms), f"Unapproved axioms detected: {unapproved}"
    return True, sorted(seen_axioms), ""


_VERIFICATION_CACHE: dict[str, LeanVerificationResult] = {}


def verify_lean_certificate(
    certificate_code: str,
    expected_statement_sha256: str | None = None,
    timeout_sec: float = 40.0,
) -> LeanVerificationResult:
    """Compiles `certificate_code` against `Principia.olean` and enforces the strict axiom audit."""
    t0 = time.perf_counter()
    stmt_hash = compute_statement_hash(certificate_code)

    if expected_statement_sha256 is not None and stmt_hash != expected_statement_sha256:
        return LeanVerificationResult(
            accepted=False,
            statement_sha256=stmt_hash,
            certificate_code=certificate_code,
            compiler_stdout="",
            compiler_stderr="",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            failure_reason=(
                f"Immutable theorem statement hash mismatch: got {stmt_hash[:12]}, "
                f"expected {expected_statement_sha256[:12]}."
            ),
        )

    full_code_hash = hashlib.sha256(certificate_code.encode("utf-8")).hexdigest()
    if full_code_hash in _VERIFICATION_CACHE:
        return _VERIFICATION_CACHE[full_code_hash]

    # Static source-level guard against forbidden escapes or user-injected axioms
    code_no_comments = re.sub(r"--[^\n]*", "", certificate_code)
    code_no_comments = re.sub(r"/-.*?-/", "", code_no_comments, flags=re.DOTALL)
    m_forbid = FORBIDDEN_TOKENS_RE.search(code_no_comments)
    if m_forbid:
        return LeanVerificationResult(
            accepted=False,
            statement_sha256=stmt_hash,
            certificate_code=certificate_code,
            compiler_stdout="",
            compiler_stderr="",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            failure_reason=f"Forbidden Lean token `{m_forbid.group(1)}` rejected before compilation.",
        )
    if USER_AXIOM_RE.search(code_no_comments):
        return LeanVerificationResult(
            accepted=False,
            statement_sha256=stmt_hash,
            certificate_code=certificate_code,
            compiler_stdout="",
            compiler_stderr="",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            failure_reason="User-declared `axiom` statements are strictly prohibited.",
        )

    lean_bin, lake_bin = find_lean_binaries()
    if not lean_bin or not lake_bin:
        return LeanVerificationResult(
            accepted=False,
            statement_sha256=stmt_hash,
            certificate_code=certificate_code,
            compiler_stdout="",
            compiler_stderr="",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            failure_reason="Lean 4 (`lean`/`lake`) binary not found on PATH.",
        )

    if not ensure_lean_kernel_built():
        return LeanVerificationResult(
            accepted=False,
            statement_sha256=stmt_hash,
            certificate_code=certificate_code,
            compiler_stdout="",
            compiler_stderr="",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            failure_reason="Failed to build precompiled `lean/Principia` library.",
        )

    lean_dir = get_lean_project_dir()
    tmp_dir = Path(tempfile.gettempdir()) / "principia_lean_certs"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PATH"] = os.pathsep.join(
        [os.path.expanduser("~/.elan/bin"), "/opt/homebrew/bin", env.get("PATH", "")]
    )

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".lean", dir=str(tmp_dir), delete=False, encoding="utf-8"
    ) as tf:
        tf.write(certificate_code)
        cert_path = Path(tf.name)

    try:
        # Fast direct `lean` invocation using Lake's prebuilt search path (`LEAN_PATH`)
        build_lib_dirs = list((lean_dir / ".lake" / "build" / "lib").glob("lean"))
        if not build_lib_dirs:
            build_lib_dirs = [lean_dir / ".lake" / "build" / "lib"]
        env["LEAN_PATH"] = os.pathsep.join(str(p) for p in build_lib_dirs)

        proc = subprocess.run(
            [lean_bin, str(cert_path)],
            cwd=str(lean_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        cert_path.unlink(missing_ok=True)
        return LeanVerificationResult(
            accepted=False,
            statement_sha256=stmt_hash,
            certificate_code=certificate_code,
            compiler_stdout="",
            compiler_stderr="Lean 4 kernel verification timed out.",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            failure_reason="TimeoutExpired",
        )
    finally:
        cert_path.unlink(missing_ok=True)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        fail_obj = LeanVerificationResult(
            accepted=False,
            statement_sha256=stmt_hash,
            certificate_code=certificate_code,
            compiler_stdout=proc.stdout,
            compiler_stderr=proc.stderr,
            elapsed_ms=elapsed_ms,
            failure_reason=(proc.stderr.strip() or proc.stdout.strip())[:400],
        )
        _VERIFICATION_CACHE[full_code_hash] = fail_obj
        return fail_obj

    audit_ok, axioms_used, audit_reason = parse_axiom_audit(proc.stdout)
    res_obj = LeanVerificationResult(
        accepted=audit_ok,
        statement_sha256=stmt_hash,
        certificate_code=certificate_code,
        compiler_stdout=proc.stdout,
        compiler_stderr=proc.stderr,
        axioms_used=axioms_used,
        elapsed_ms=elapsed_ms,
        failure_reason="" if audit_ok else audit_reason,
    )
    _VERIFICATION_CACHE[full_code_hash] = res_obj
    return res_obj


def apply_proof_repair(
    original_certificate: str,
    proof_patches: dict[str, str],
    helper_lemmas: str = "",
) -> str:
    """Replaces only `-- BEGIN_PROOF_<slot>` ... `-- END_PROOF_<slot>` tactic bodies and optional
    helper lemmas while preserving every generated `def` and `theorem` signature byte-for-byte."""
    updated = original_certificate
    if helper_lemmas.strip():
        updated = re.sub(
            r"-- BEGIN_HELPERS.*?-- END_HELPERS",
            f"-- BEGIN_HELPERS\n{helper_lemmas.strip()}\n-- END_HELPERS",
            updated,
            flags=re.DOTALL,
        )
    for slot, new_tactic_body in proof_patches.items():
        indented = "\n".join(
            ("    " + ln.lstrip()) if ln.strip() else ""
            for ln in new_tactic_body.strip().splitlines()
        )
        pattern = rf"(-- BEGIN_PROOF_{re.escape(slot)}\n).*?(\n\s*-- END_PROOF_{re.escape(slot)})"
        updated = re.sub(
            pattern,
            rf"\g<1>{indented}\g<2>",
            updated,
            flags=re.DOTALL,
        )
    return updated
