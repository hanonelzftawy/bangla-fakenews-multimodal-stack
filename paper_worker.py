"""Session-aware orchestration around the sealed V4 analysis modules."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, Thread
from typing import Any

import numpy as np
import pandas as pd

from paper_session import bundle, read_json, verify_outputs
from v4_pipeline import evaluate, workflow
from v4_pipeline.core import (
    ArrayCache,
    Protocol,
    atomic_bytes,
    file_sha256,
    fingerprint,
    write_json,
)
from v4_pipeline.data import Dataset
from v4_pipeline.design import Fold, validate_fold
from v4_pipeline.models import Features
from v4_pipeline.report import metrics


class SessionPause(RuntimeError):
    """End a time-bounded full run after a durable cache transaction."""


@dataclass
class Session:
    """Track checkpoint boundaries while keeping the scientific config frozen."""

    output: Path
    deadline: float
    mode: str
    interval: float
    last_snapshot: float = field(default_factory=time.monotonic)
    phase: str = "Validating packages, images, groups and runtime"
    root: Path | None = None
    plans: list[Fold] = field(default_factory=list)
    completed: int = 0
    feature_rows: int = 0
    started: float = field(default_factory=time.monotonic)

    @property
    def delivery(self) -> Path:
        """Return the writable export folder outside frozen experiment runs."""
        return self.output.parent / "v4_delivery"

    def announce(self, phase: str) -> None:
        """Emit current processing phase and elapsed session time."""
        self.phase = phase
        elapsed = (time.monotonic() - self.started) / 60
        print(f"[{elapsed:.1f} min] {phase}", flush=True)

    def heartbeat(self, stop: Event) -> None:
        """Show progress while a long OCR chunk or model fit occupies the worker."""
        while not stop.wait(60):
            free = shutil.disk_usage(self.output).free / 2**30
            elapsed = (time.monotonic() - self.started) / 60
            print(f"[{elapsed:.1f} min] {self.phase} | {free:.1f} GiB free", flush=True)

    def checkpoint(self, *, force: bool = False) -> None:
        """Save a self-contained restart archive on schedule or before a pause."""
        if self.mode not in {"full", "resume"} or self.root is None:
            return
        expired = time.time() >= self.deadline
        if expired:
            raise SessionPause("Session budget reached. Resume from saved work.")
        if force or time.monotonic() - self.last_snapshot >= self.interval:
            bundle(self.output, self.delivery / "V4_RESUME.zip")
            self.last_snapshot = time.monotonic()


def compact_key(provenance: dict[str, Any]) -> dict[str, Any]:
    """Bind the entire ordered V4 record to a short on-disk cache header."""
    return {
        "schema": "v4-paper-session-1",
        "channel": provenance["channel"],
        "fold_assignment": provenance["fold_assignment"],
        "full_provenance_sha256": fingerprint(provenance),
    }


def observe(session: Session) -> None:
    """Attach checkpoint and reporting observers to this private worker process."""
    original_features = workflow.feature_inputs
    original_fold = workflow.run_fold
    original_manifest = workflow.save_fold_manifest

    class SessionCache(ArrayCache):
        """Read original entries and retain exact full-record digests for new fits."""

        def load(
            self,
            name: str,
            provenance: dict[str, Any],
            shapes: dict[str, tuple[int, ...]],
        ) -> dict[str, np.ndarray] | None:
            """Use the engine's shape, dtype, integrity and finite-value checks."""
            if name == "features":
                size = shapes["ocr"][0]
                session.announce(
                    f"OCR + CLIP | processing rows {session.feature_rows + 1}"
                    f"–{session.feature_rows + size}"
                )
                cached = super().load(name, provenance, shapes)
                if cached is not None:
                    session.feature_rows += size
                    session.announce(
                        f"Verified feature cache | {session.feature_rows} rows"
                    )
                return cached
            if session.mode not in {"full", "resume"}:
                return super().load(name, provenance, shapes)
            current = super().load(name, compact_key(provenance), shapes)
            if current is not None:
                return current
            previous = super().load(name, provenance, shapes)
            if previous is None:
                tag, inner, _ = provenance["fold_assignment"]
                session.announce(f"Training {name} | {tag} | inner {inner + 1}")
            return previous

        def save(
            self, name: str, provenance: dict[str, Any], arrays: dict[str, np.ndarray]
        ) -> None:
            """Save new work atomically before checking the session time budget."""
            key = provenance
            if name != "features" and session.mode in {"full", "resume"}:
                key = compact_key(provenance)
            super().save(name, key, arrays)
            if name == "features":
                session.feature_rows += len(arrays["ocr"])
                found = int((arrays["ocr_status"] == "text_extracted").sum())
                session.announce(
                    f"Saved features | {session.feature_rows} rows | "
                    f"OCR text in {found}/{len(arrays['ocr'])} this batch"
                )
            session.checkpoint()

    def manifest(dataset: Dataset, plans: list[Fold], path: Path) -> None:
        """Capture the verified main schedule after the existing pilot gate."""
        original_manifest(dataset, plans, path)
        if path.parent.parent == session.output / (
            "full" if session.mode == "resume" else session.mode
        ):
            session.plans = plans.copy()
            session.root = path.parent
            source = Path(__file__).resolve().parent
            record = {
                "launcher_sha256": {
                    name: file_sha256(source / name)
                    for name in ("paper_worker.py", "paper_session.py")
                },
                "omp_thread_limit": os.environ.get("OMP_THREAD_LIMIT"),
                "preview_rule": "First nested repeat, category_only and sparse, raw p >= 0.5",
                "preview_use": "Interim diagnostics only. No selection or tuning.",
            }
            write_json(path.parent / "drivers" / f"{fingerprint(record)}.json", record)

    def features(
        dataset: Dataset,
        config: Protocol,
        environment: dict[str, Any],
        cache: ArrayCache,
        assets: Path,
    ) -> Features:
        """Produce an early control table before the long image stage."""
        if session.root is not None and cache.root.parent == session.root:
            session.announce(f"Frozen schedule | {len(session.plans)} outer jobs")
            if config.mode == "full":
                session.checkpoint(force=True)
                early_controls(session, dataset, config, environment, cache)
        session.feature_rows = 0
        session.announce(f"Fixed features | {len(dataset.samples)} total rows")
        return original_features(dataset, config, environment, cache, assets)

    def fold(
        dataset: Dataset,
        features: Features,
        plan: Fold,
        experiments: tuple[Any, ...],
        config: Protocol,
        environment: dict[str, Any],
        dataset_hash: str,
        cache: ArrayCache,
        lock_path: Path,
    ) -> evaluate.FoldResult:
        """Export a completed fold only after the original decision lock."""
        session.announce(f"Fitting or restoring {plan.tag()}")
        outcome = original_fold(
            dataset,
            features,
            plan,
            experiments,
            config,
            environment,
            dataset_hash,
            cache,
            lock_path,
        )
        if config.mode in {"full", "smoke"} and session.root == lock_path.parent.parent:
            session.completed += 1
            folder = session.root / "interim"
            atomic_bytes(
                folder / f"fold_{session.completed:02d}.csv",
                outcome.predictions.to_csv(index=False).encode("utf-8"),
            )
            summary = []
            for model, frame in outcome.predictions.groupby("model"):
                summary.append(
                    {
                        "status": "INTERIM" if config.mode == "full" else "SMOKE",
                        "fold": plan.tag(),
                        "model": model,
                        **metrics(
                            frame.y.to_numpy(),
                            frame.p_fake.to_numpy(),
                            frame.prediction.to_numpy(),
                            config.ece_bins,
                        ),
                    }
                )
            table = pd.DataFrame(summary)
            atomic_bytes(
                folder / f"metrics_{session.completed:02d}.csv",
                table.to_csv(index=False).encode("utf-8"),
            )
            session.announce(
                f"Saved {session.completed}/{len(session.plans)} | {plan.tag()} | interim only"
            )
            print(
                table.loc[
                    table.model.isin(["banglabert", "full_stack"]),
                    ["model", "n", "accuracy", "macro_f1"],
                ].to_string(index=False),
                flush=True,
            )
            if session.completed == len(session.plans):
                session.announce(
                    "Finalizing evaluation, uncertainty estimates and figures"
                )
            session.checkpoint(force=session.completed == 1)
        return outcome

    workflow.save_fold_manifest = manifest
    workflow.ArrayCache = SessionCache
    workflow.feature_inputs = features
    workflow.run_fold = fold


def early_controls(
    session: Session,
    dataset: Dataset,
    config: Protocol,
    environment: dict[str, Any],
    cache: ArrayCache,
) -> None:
    """Warm the exact primary base cache and report raw 0.5 control scores."""
    assert session.root is not None
    plans = [
        p
        for p in session.plans
        if p.track == "nested_grouped" and p.seed == config.outer_seeds[0]
    ]
    if len(plans) != config.outer_folds:
        raise ValueError("Incomplete first repeat in the frozen fold manifest.")
    cohort_hash = read_json(session.root / "protocol_lock.json")["dataset_fingerprint"]
    controls = session.root / "interim" / "controls"
    for channel in ("category_only", "sparse"):
        parts = []
        for plan in plans:
            validate_fold(dataset, plan)
            session.announce(f"First-repeat raw control | {channel} | {plan.tag()}")
            # These two branches consume only the verified article fields.
            bank, _, _, _ = evaluate.base_bank(
                dataset,
                None,
                plan,
                config,
                environment,
                cohort_hash,
                cache,
                (channel,),
                True,
            )
            p = bank[channel]["evaluation"]
            part = pd.DataFrame(
                {
                    "status": "INTERIM_RAW_CONTROL",
                    "model": channel,
                    "seed": plan.seed,
                    "fold": plan.outer,
                    "sample_id": [
                        dataset.samples[i].sample_id for i in plan.evaluation
                    ],
                    "group": [dataset.group_ids[i] for i in plan.evaluation],
                    "raw_p_fake": p,
                    "prediction": (p >= 0.5).astype(int),
                    "y": evaluate.labels(dataset, plan.evaluation),
                }
            )
            atomic_bytes(
                controls / f"{channel}_{plan.outer}.csv",
                part.to_csv(index=False).encode("utf-8"),
            )
            parts.append(part)
        frame = pd.concat(parts, ignore_index=True)
        expected = {
            row.sample_id for row in dataset.samples if row.original_split == "train"
        }
        if frame.sample_id.duplicated().any() or set(frame.sample_id) != expected:
            raise ValueError("Raw control evaluation coverage mismatch.")
        result = metrics(
            frame.y.to_numpy(),
            frame.raw_p_fake.to_numpy(),
            frame.prediction.to_numpy(),
            config.ece_bins,
        )
        table = pd.DataFrame(
            [
                {
                    "status": "INTERIM_RAW_CONTROL",
                    "model": channel,
                    "seed": config.outer_seeds[0],
                    "threshold": 0.5,
                    **result,
                }
            ]
        )
        atomic_bytes(
            controls / f"{channel}_summary.csv",
            table.to_csv(index=False).encode("utf-8"),
        )
        print(
            table[["status", "model", "n", "accuracy", "macro_f1"]].to_string(
                index=False
            ),
            flush=True,
        )
        session.checkpoint(force=True)


def main() -> None:
    """Execute one scientific stage, preserving evidence across Kaggle sessions."""
    source = Path(__file__).resolve().parent
    config = Protocol.load(source / "protocol.json")
    output = Path(config.output_root).resolve()
    output.mkdir(parents=True, exist_ok=True)
    session = Session(
        output,
        float(os.environ["V4_END"]),
        config.mode,
        float(os.environ.get("V4_SNAPSHOT_MINUTES", "30")) * 60,
    )
    source_hashes = {
        name: file_sha256(source / name)
        for name in ("paper_worker.py", "paper_session.py")
    }
    observe(session)
    session.announce(session.phase)
    stop = Event()
    worker = Thread(target=session.heartbeat, args=(stop,), daemon=True)
    worker.start()
    try:
        try:
            root, status = workflow.execute(config, source / "v4_pipeline")
        except SessionPause as exc:
            assert session.root is not None
            root = session.root
            status = read_json(root / "status.json")
            status.update(status="PAUSED", reason=str(exc), scientific_results=False)
            write_json(root / "status.json", status)
            preflight = read_json(root / "preflight.json")
            write_json(root / "preflight.json", {**preflight, "run": status})
            workflow.checksum_tree(root)
            bundle(output, session.delivery / "V4_RESUME.zip")
            sys.exit(75)
        except Exception:
            track = "full" if config.mode == "resume" else config.mode
            reports = list((output / track).glob("*/preflight.json"))
            reports.extend((output / track).glob("*/resume_rejected_*.json"))
            if reports:
                latest = max(reports, key=lambda p: p.stat().st_mtime_ns)
                data = read_json(latest)
                print(
                    latest,
                    {
                        k: data.get(k)
                        for k in (
                            "host_issues",
                            "asset_issues",
                            "dependency_issues",
                            "run",
                        )
                    },
                    flush=True,
                )
            if session.root is not None and config.mode in {"full", "resume"}:
                bundle(output, session.delivery / "V4_RESUME.zip")
            raise
    finally:
        stop.set()
        worker.join()
    print(root, json.dumps(status, ensure_ascii=False), flush=True)
    if config.mode == "pilot":
        bundle(output, session.delivery / "V4_RESUME.zip")
    else:
        if config.mode != "audit":
            verify_outputs(root)
        archive = {"smoke": "V4_SMOKE", "audit": "V4_AUDIT"}.get(
            config.mode, "V4_RESULTS"
        )
        write_json(session.delivery / f"{archive}_launcher.json", source_hashes)
        bundle(output, session.delivery / f"{archive}.zip", final=True)


if __name__ == "__main__":
    main()
