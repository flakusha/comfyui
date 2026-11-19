#!/usr/bin/env python3
"""Shared helpers for the fork-local orchestration scripts.

scripts/update_local.py and scripts/start_local.py both operate on this repo
checkout and shell out to git / uv / the .venv; this module keeps the path
resolution, GPU detection, and subprocess discipline in one place. Stdlib only;
pathlib and os names only, so behavior is identical on POSIX and Windows (no sh-isms).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NoReturn

REPO_ROOT = Path(__file__).resolve().parent.parent
VENV_DIR = REPO_ROOT / ".venv"


# ---------------------------------------------------------------------------
# Color: only on an interactive TTY. Piped/redirected/agent output stays
# byte-identical plain text (zero ANSI escapes). NO_COLOR presence (any
# value, incl. empty -- https://no-color.org) or TERM=dumb disables, as does
# the --no-color CLI override (force_no_color). FORCE_COLOR is deliberately
# not honored: it would put escapes into captured output.
# ---------------------------------------------------------------------------

_no_color_forced = False


def color_enabled(stream=None) -> bool:
    """True only when `stream` (default stdout) is a TTY and color is allowed."""
    if _no_color_forced or "NO_COLOR" in os.environ or os.environ.get("TERM") == "dumb":
        return False
    target = sys.stdout if stream is None else stream
    try:
        return bool(target.isatty())
    except (AttributeError, ValueError):
        return False


def force_no_color() -> None:
    """CLI --no-color override: disable color for the rest of the process."""
    global _no_color_forced
    _no_color_forced = True


def paint(text: str, code: str, *, stream=None) -> str:
    """`text` wrapped in ANSI `code` on a TTY, unchanged otherwise."""
    return f"\x1b[{code}m{text}\x1b[0m" if color_enabled(stream) else text


def paint_step(text: str, *, stream=None) -> str:
    return paint(text, "1;36", stream=stream)


def paint_ok(text: str, *, stream=None) -> str:
    return paint(text, "32", stream=stream)


def paint_warn(text: str, *, stream=None) -> str:
    return paint(text, "33", stream=stream)


def paint_error(text: str, *, stream=None) -> str:
    return paint(text, "31", stream=stream)


def _exe(name: str) -> str:
    """Executable file name inside a venv, suffixed for Windows layouts."""
    return f"{name}.exe" if os.name == "nt" else name


def venv_bin_dir() -> Path:
    """Directory holding a venv's executables on this platform."""
    return VENV_DIR / ("Scripts" if os.name == "nt" else "bin")


def venv_python() -> Path:
    """Interpreter of the repo-managed .venv."""
    return venv_bin_dir() / _exe("python")


def venv_tool(name: str) -> Path:
    """Console script (ruff, ...) inside the repo-managed .venv."""
    return venv_bin_dir() / _exe(name)


def run_cmd(cmd: list[str], *, env: dict[str, str] | None = None) -> int:
    """Run a command with stdio inherited; return its exit status.

    A missing executable yields 127 — the `command not found` status the
    shell `|| exit` / `|| true` sites were written against.
    """
    try:
        return subprocess.run(cmd, env=env).returncode
    except OSError as exc:
        print(paint_error(f"{cmd[0]}: {exc}", stream=sys.stderr), file=sys.stderr)
        return 127


def run_quietly(cmd: list[str]) -> None:
    """Run a command and ignore the outcome — the shell `|| true` sites."""
    run_cmd(cmd)


def fail(message: str) -> NoReturn:
    """Print a fatal message to stderr and exit 1 (shell `echo ... >&2; exit 1`)."""
    print(paint_error(message, stream=sys.stderr), file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------------------
# GPU detection: pick the hardware + ROCm arch extras for this machine.
#
# Order: explicit override (COMFYUI_GPU_EXTRA / COMFYUI_ROCM_ARCH) > detected
# hardware. Detection is best-effort stdlib probing (PCI IDs via sysfs/lspci,
# vendor device nodes); unknown hardware falls back to None and the caller uses
# its default (rocm + gfx1100 on linux x86_64, matching this box).
# ---------------------------------------------------------------------------

#: gfx target -> arch extra (pyproject `rocm-arch-<target>`).
ROCM_ARCH_EXTRAS: dict[str, str] = {
    "gfx1100": "rocm-arch-gfx1100",
    "gfx1101": "rocm-arch-gfx1101",
    "gfx1151": "rocm-arch-gfx1151",
    "gfx1200": "rocm-arch-gfx1200",
    "gfx1201": "rocm-arch-gfx1201",
    "gfx942": "rocm-arch-gfx942",
    "gfx950": "rocm-arch-gfx950",
}

#: AMD PCI device IDs (high word of the sub-device) -> gfx target. Covers the
#: arch extras above; unknown AMD cards fall back to gfx1100 (this box).
_AMD_PCI_TO_GFX: dict[str, str] = {
    "744c": "gfx1100",  # RX 7900 XTX / XT (Navi 31)
    "7448": "gfx1100",  # RX 7900 GRE (Navi 31)
    "745e": "gfx1101",  # RX 7800 XT (Navi 32)
    "7460": "gfx1101",  # RX 7700 XT (Navi 32)
    "747e": "gfx1101",  # RX 7600 XT (Navi 33 — same family kernels)
    "7480": "gfx1151",  # Strix Halo (Navi 3.5 APU)
    "7590": "gfx1201",  # RX 9070 / XT (Navi 44)
    "75a0": "gfx1200",  # RX 9060 / XT (Navi 44)
    "7408": "gfx942",  # MI300
    "7410": "gfx950",  # MI325
}


def _arch_extra(arch: str) -> str:
    """Arch env value -> extra name; an unknown target is a fatal misconfiguration."""
    extra = ROCM_ARCH_EXTRAS.get(arch)
    if extra is None:
        fail(
            f"unknown COMFYUI_ROCM_ARCH={arch!r}; choose one of: "
            + ", ".join(ROCM_ARCH_EXTRAS)
        )
    return extra


def _read_sysfs_pci_ids() -> list[str]:
    """Lowercase AMD/Intel/NVIDIA PCI device-id high words from sysfs."""
    ids: list[str] = []
    by_path = Path("/sys/bus/pci/devices")
    if not by_path.is_dir():
        return ids
    try:
        entries = sorted(by_path.iterdir())
    except OSError:
        return ids
    for entry in entries:
        try:
            vendor = (entry / "vendor").read_text().strip().lower()
            device = (entry / "device").read_text().strip().lower()
        except OSError:
            continue
        if vendor in ("0x1002", "0x8086", "0x10de"):
            ids.append(f"{vendor}:{device.removeprefix('0x')}")
    return ids


def _lspci_ids() -> list[str]:
    """Fallback PCI probe when sysfs is unavailable (macOS, containers)."""
    lspci = shutil.which("lspci")
    if lspci is None:
        return []
    try:
        out = subprocess.run(
            [lspci, "-n"],
            capture_output=True, text=True, timeout=10,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    ids: list[str] = []
    for line in out.splitlines():
        m = re.search(r"(1002|8086|10de):([0-9a-f]{4})", line.lower())
        if m:
            ids.append(f"0x{m.group(1)}:{m.group(2)}")
    return ids


def detect_gpu() -> tuple[str | None, str | None]:
    """Return (hardware_extra, rocm_arch_extra) for this machine.

    hardware_extra is one of the rocm-arch-*, rocm-arch-all, cuda, xpu, or
    cpu extras (None = caller default). rocm_arch_extra echoes the arch
    extra on ROCm machines, else None. Mixed-gfx boxes (two or more distinct
    AMD targets) resolve to rocm-arch-all. Env overrides win: COMFYUI_GPU_EXTRA
    forces the hardware extra, COMFYUI_ROCM_ARCH forces the gfx target
    (e.g. gfx1201).
    """
    override = os.environ.get("COMFYUI_GPU_EXTRA", "").strip()
    if override:
        arch = os.environ.get("COMFYUI_ROCM_ARCH", "").strip().lower()
        arch_extra = _arch_extra(arch) if arch else None
        return override, arch_extra
    arch = os.environ.get("COMFYUI_ROCM_ARCH", "").strip().lower()
    if arch:
        extra = _arch_extra(arch)
        return extra, extra
    pci = _read_sysfs_pci_ids() or _lspci_ids()
    seen = {entry.split(":", 1)[0] for entry in pci}
    if "0x10de" in seen:
        return "cuda", None
    if "0x8086" in seen:
        # Intel discrete (Arc) or integrated with XPU runtime: the xpu extra
        # covers both; CPU fallback stays a manual --extra cpu choice.
        return "xpu", None
    amd_targets = [
        _AMD_PCI_TO_GFX.get(entry.split(":", 1)[1])
        for entry in pci
        if entry.startswith("0x1002:")
    ]
    amd_targets = [t for t in amd_targets if t]
    if amd_targets:
        if len(set(amd_targets)) > 1:
            # Mixed-gfx box (e.g. gfx11xx + gfx12xx): the union extra carries
            # every arch's device kernels, so both GPUs run under one venv.
            return "rocm-arch-all", "rocm-arch-all"
        target = amd_targets[0]
        return ROCM_ARCH_EXTRAS.get(target), ROCM_ARCH_EXTRAS.get(target)
    if Path("/dev/kfd").exists():
        return ROCM_ARCH_EXTRAS["gfx1100"], ROCM_ARCH_EXTRAS["gfx1100"]
    return None, None
