"""Kaggle session controls and portable evidence for the frozen V4 workflow."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON evidence record."""
    return json.loads(path.read_bytes())


def display_archive(path: Path) -> None:
    """Show a notebook-relative download link or a path outside the project."""
    from IPython.display import FileLink, display

    relative = path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path
    display(FileLink(str(relative)))


def discover(input_root: Path) -> Path | None:
    """Find one unambiguous V4 checkpoint or pilot in attached Kaggle outputs."""
    if not input_root.is_dir():
        return None
    receipts = []
    archives = []
    pilots = []
    for parent, dirs, files in os.walk(input_root):
        skip = {
            "_source",
            "_assets",
            "cache",
            "multibanfakedetect-multimodal-bangla-fake-news",
        }
        dirs[:] = [d for d in dirs if d not in skip]
        for name, candidates in (
            ("pilot_receipt.json", receipts),
            ("V4_RESUME.zip", archives),
            ("V4_PILOT_RESULTS.zip", pilots),
        ):
            if name in files:
                candidates.append(Path(parent) / name)
    trees = {path.parents[2] for path in receipts if path.parent.parent.name == "pilot"}
    for choices in (
        [p for p in trees if (p / "full").is_dir()],
        archives,
        list(trees),
        pilots,
        [p.parent for p in receipts],
    ):
        if len(choices) > 1:
            raise ValueError(f"Set RESTORE_FROM to one of {choices}.")
        if choices:
            return choices[0]
    return None


def _target(name: str, flat: bool) -> Path | None:
    """Allow only non-executable V4 evidence and caches inside the staging tree."""
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError(f"Unsafe checkpoint path {name!r}.")
    if path.suffix.lower() not in {".csv", ".json", ".npz", ".log", ".png", ".txt"}:
        return None
    if flat:
        path = PurePosixPath("pilot", "imported", path)
    elif "v4_runs" in path.parts:
        path = PurePosixPath(*path.parts[path.parts.index("v4_runs") + 1 :])
    if len(path.parts) < 3 or path.parts[0] not in {"pilot", "full"}:
        return None
    if "fixtures" in path.parts or (path.parts[0] == "pilot" and "cache" in path.parts):
        return None
    return Path(*path.parts)


def restore(source: Path, root: Path) -> None:
    """Stage an existing V4 tree or a portable archive into an empty workspace."""
    if (root / "pilot").exists() or (root / "full").exists():
        raise ValueError(
            "Existing V4 results found. Use a fresh output directory to import."
        )
    root.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        staged = Path(temp)
        if source.is_dir():
            flat = (source / "pilot_receipt.json").is_file()
            bases = [source] if flat else [source / "pilot", source / "full"]
            for file in (f for base in bases for f in base.rglob("*")):
                if not file.is_file() or file.is_symlink():
                    continue
                relative = _target(file.relative_to(source).as_posix(), flat)
                if relative:
                    dest = staged / relative
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(file, dest)
        else:
            with zipfile.ZipFile(source) as archive:
                flat = "pilot_receipt.json" in archive.namelist()
                for member in archive.infolist():
                    if member.is_dir():
                        continue
                    relative = _target(member.filename, flat)
                    if relative:
                        dest = staged / relative
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        if member.file_size > shutil.disk_usage(staged).free:
                            raise OSError("Insufficient space for the checkpoint.")
                        with archive.open(member) as src, dest.open("xb") as dst:
                            shutil.copyfileobj(src, dst)
        if not any((staged / "pilot").glob("*/pilot_receipt.json")):
            raise ValueError(
                "The selected checkpoint does not contain a pilot receipt."
            )
        root.mkdir(parents=True, exist_ok=True)
        for folder in ("full", "pilot"):
            if (staged / folder).exists():
                (staged / folder).rename(root / folder)
    print(
        f"Imported {source}. The scientific gate will verify the receipt.", flush=True
    )


def bundle(root: Path, destination: Path, *, final: bool = False) -> None:
    """Replace a portable ZIP only after all members have been written."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        staged = Path(stream.name)
    try:
        with zipfile.ZipFile(
            staged, "w", zipfile.ZIP_DEFLATED, compresslevel=1
        ) as archive:
            modes = {"V4_SMOKE.zip": ("smoke",), "V4_AUDIT.zip": ("audit",)}.get(
                destination.name, ("pilot", "full")
            )
            for mode in modes:
                for file in sorted((root / mode).rglob("*")):
                    if not file.is_file() or file.is_symlink():
                        continue
                    rel = file.relative_to(root)
                    if "fixtures" in rel.parts or file.name == ".writer.lock":
                        continue
                    if (
                        mode == "pilot"
                        and not (
                            root / mode / rel.parts[1] / "pilot_receipt.json"
                        ).is_file()
                    ):
                        continue
                    if (
                        mode == "full"
                        and not (
                            root / mode / rel.parts[1] / "run_binding.json"
                        ).is_file()
                    ):
                        continue
                    if "cache" in rel.parts and (final or mode != "full"):
                        continue
                    if file.suffix not in {
                        ".json",
                        ".csv",
                        ".log",
                        ".txt",
                        ".png",
                        ".npz",
                    }:
                        continue
                    if file.suffix == ".npz" and not file.with_suffix(".json").exists():
                        continue
                    archive.write(file, rel.as_posix())
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)
    print(
        f"Saved {destination.name} ({destination.stat().st_size / 2**20:.1f} MiB)",
        flush=True,
    )


def session_modes(root: Path, mode: str) -> list[str]:
    """Recover a bound full run, or schedule the pilot before a new full run."""
    if mode != "auto":
        return [mode]
    runs = list((root / "full").glob("*/run_binding.json"))
    if len(runs) > 1:
        raise ValueError(
            "Multiple full bindings found. Select the intended V4 output tree."
        )
    if runs:
        status = runs[0].with_name("status.json")
        if status.exists() and read_json(status).get("status") == "INTERNAL_COMPLETE":
            return ["export"]
        return ["resume"]
    if any((root / "pilot").glob("*/pilot_receipt.json")):
        return ["full"]
    return ["pilot", "full"]


def dependency_constraints(root: Path) -> list[str]:
    """Recover exact dependency versions from a checksummed trusted pilot."""
    bindings = list((root / "full").glob("*/run_binding.json"))
    expected = read_json(bindings[0])["signature"] if bindings else None
    for receipt in sorted((root / "pilot").glob("*/pilot_receipt.json")):
        data = read_json(receipt)
        if expected and data.get("signature") != expected:
            continue
        lock = receipt.with_name("protocol_lock.json")
        if not lock.is_file() or hashlib.sha256(
            lock.read_bytes()
        ).hexdigest() != data.get("files", {}).get(lock.name):
            continue
        versions = read_json(lock)["environment"]["installed_distributions"]
        return [
            f"{package}=={version}"
            for package, version in versions
            if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", package)
            and re.fullmatch(r"[0-9][0-9a-zA-Z.+!-]*", version)
            and package.lower() not in {"normalizer", "pip"}
        ]
    return []


def run_session(source: Path, mode: str, hours: float, restore_from: str) -> None:
    """Launch the frozen analysis in its isolated runtime and display saved work."""
    import platform
    import runpy
    import subprocess
    import sys

    if mode not in {"auto", "pilot", "resume", "full", "smoke", "audit", "export"}:
        raise ValueError(f"Unsupported session mode {mode!r}.")
    if not 0 < hours <= 72:
        raise ValueError("Set SESSION_HOURS to a positive value up to 72.")
    root = Path(os.environ["V4_OUTPUT_ROOT"]).resolve()
    delivery = root.parent / "v4_delivery"
    deadline = time.time() + hours * 3600
    if mode not in {"smoke", "audit"} and not any(
        (root / track).exists() for track in ("full", "pilot")
    ):
        attached = (
            Path(restore_from) if restore_from else discover(Path("/kaggle/input"))
        )
        if attached:
            restore(attached, root)
    jobs = session_modes(root, mode)
    print("Schedule:", " → ".join(jobs), flush=True)
    if jobs == ["resume"]:
        binding = next((root / "full").glob("*/run_binding.json"), None)
        if binding is None:
            raise ValueError(
                "Resume needs the bound full run and matching pilot. Use auto for a new run."
            )
        cache = binding.parent / "cache"
        print(
            "Found cached feature batches",
            len(list(cache.glob("features-*.npz"))),
            "| Cached BERT fits",
            len(list(cache.glob("banglabert-*.npz"))),
            "| Pending validation",
            flush=True,
        )
    python = Path(sys.executable)
    env = os.environ.copy()
    if jobs == ["export"]:
        finished = list((root / "full").glob("*/run_binding.json"))
        if (
            len(finished) != 1
            or read_json(finished[0].with_name("status.json"))["status"]
            != "INTERNAL_COMPLETE"
        ):
            raise ValueError("Export requires one completed full run.")
        verify_outputs(finished[0].parent)
        bundle(root, delivery / "V4_RESULTS.zip", final=True)
        return
    if mode not in {"smoke", "audit"}:
        bootstrap = runpy.run_path(str(source / "notebook_environment.py"))
        if os.environ.get("V4_INSTALL", "1") == "1":
            os.environ["PIP_NO_CACHE_DIR"] = "1"
            pins = dependency_constraints(root)
            previous = os.environ.get("PIP_CONSTRAINT")
            try:
                if pins and not previous:
                    constraints = source / "resume_constraints.txt"
                    constraints.write_text("\n".join(pins) + "\n", encoding="ascii")
                    os.environ["PIP_CONSTRAINT"] = str(constraints)
                    print(
                        "Using verified pilot package constraints",
                        len(pins),
                        flush=True,
                    )
                python = bootstrap["provision_python"](python, source)
            finally:
                if previous is None:
                    os.environ.pop("PIP_CONSTRAINT", None)
            env = bootstrap["isolated_subprocess_env"]()
            if sys.platform == "linux" and platform.machine() == "x86_64":
                env = bootstrap["provision_kaggle_tesseract"](root, env)
        env.setdefault("V4_FETCH_ASSETS", "1")
        env["OMP_THREAD_LIMIT"] = "1"
    env.update(MPLBACKEND="Agg", PYTHONIOENCODING="utf-8", V4_END=str(deadline))
    for job in jobs:
        if job in {"full", "resume"}:
            for receipt in sorted((root / "pilot").glob("*/pilot_receipt.json")):
                profile = receipt.with_name("pilot_resources.json")
                if profile.is_file():
                    projection = read_json(profile).get("scientific_projection", {})
                    if "nominal_transformer_fit_hours" in projection:
                        print(
                            "Pilot linear estimate for all transformer fits (hours)",
                            round(projection["nominal_transformer_fit_hours"], 1),
                            "| Planning estimate only. Excludes OCR, other models and reporting.",
                            flush=True,
                        )
                        break
        if job == "full" and time.time() >= deadline:
            print(
                "Pilot saved. Continue with auto and its checkpoint in the next session."
            )
            return
        env["V4_MODE"] = job
        command = [str(python), "-u", str(source / "paper_worker.py")]
        linked = False
        with subprocess.Popen(
            command,
            cwd=source,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                if line.startswith("Saved V4_RESUME.zip") and not linked:
                    display_archive(delivery / "V4_RESUME.zip")
                    linked = True
            code = process.wait()
        if code == 75:
            print(
                "Session paused at a saved boundary. Keep V4_RESUME.zip for the next session."
            )
            return
        if code:
            raise subprocess.CalledProcessError(code, command)


def verify_outputs(run: Path) -> None:
    """Verify the final evidence inventory before presenting manuscript tables."""
    inventory = (run / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    checked = set()
    for line in inventory:
        digest, name = line.split("  ", 1)
        file = (run / name).resolve()
        if not file.is_relative_to(run.resolve()):
            raise ValueError("Invalid path in output inventory.")
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch: {name}")
        checked.add(name)
    required = {
        "experiment_results.csv",
        "paired_bootstrap.csv",
        "status.json",
        "sample_predictions.csv",
        "protocol_lock.json",
        "fold_manifest.csv",
    }
    if not required.issubset(checked):
        raise ValueError("Incomplete evidence inventory.")


def show_outputs(root: Path, mode: str) -> None:
    """Link the current checkpoint and display only validated completed tables."""
    import pandas as pd
    from IPython.display import display

    delivery = root.parent / "v4_delivery"
    links = {
        "smoke": ("V4_SMOKE.zip",),
        "audit": ("V4_AUDIT.zip",),
        "pilot": ("V4_RESUME.zip",),
    }.get(mode, ("V4_RESUME.zip", "V4_RESULTS.zip"))
    for name in links:
        file = delivery / name
        if file.is_file():
            display_archive(file)
    track = mode if mode in {"smoke", "audit", "pilot"} else "full"
    for path in sorted((root / track).glob("*/status.json")):
        status = read_json(path)
        print(path.parent.name, status["status"])
        if status["status"] not in {"INTERNAL_COMPLETE", "SMOKE_COMPLETE"}:
            continue
        verify_outputs(path.parent)
        results = pd.read_csv(path.parent / "experiment_results.csv")
        selected = results[
            results.track.eq("nested_grouped")
            & results.stage.eq("locked_calibrated")
            & results.model.isin(["banglabert", "sparse", "full_stack"])
        ]
        display(
            selected[["model", "seed", "n", "accuracy", "macro_f1", "roc_auc"]].round(4)
        )
        intervals = pd.read_csv(path.parent / "paired_bootstrap.csv")
        display(
            intervals[
                intervals.model.eq("full_stack")
                & intervals.reference.eq("banglabert")
                & intervals.method.eq("similarity_group")
            ][["metric", "delta", "ci_lower", "ci_upper"]].round(4)
        )
