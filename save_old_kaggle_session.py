"""Copy this whole cell into the original Kaggle session to preserve V4 progress."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from IPython.display import FileLink, display

v4_root = Path(os.getenv("V4_OUTPUT_ROOT", "/kaggle/working/v4_runs")).resolve()
v4_receipts = sorted((v4_root / "pilot").glob("*/pilot_receipt.json"))
v4_bindings = sorted((v4_root / "full").glob("*/run_binding.json"))

if not v4_receipts:
    raise FileNotFoundError(
        "No completed pilot in this workspace. Preserve any old full folder "
        "and locate its original V4_PILOT_RESULTS.zip."
    )
if len(v4_bindings) > 1:
    raise ValueError(f"Select one full run before export: {v4_bindings}")

v4_runs = [item.parent for item in v4_receipts + v4_bindings]
v4_zip = v4_root.parent / "V4_RESUME.zip"
if v4_zip.exists():
    raise FileExistsError(f"Preserve the existing {v4_zip} before exporting again.")
v4_extensions = {".json", ".npz", ".csv", ".txt", ".log", ".png"}

with NamedTemporaryFile(dir=v4_zip.parent, delete=False) as v4_tmp:
    v4_staging = Path(v4_tmp.name)
try:
    with ZipFile(v4_staging, "w", ZIP_DEFLATED, compresslevel=1) as v4_archive:
        for v4_run in v4_runs:
            for v4_file in sorted(v4_run.rglob("*")):
                if v4_file.is_symlink() or not v4_file.is_file():
                    continue
                v4_rel = v4_file.relative_to(v4_root)
                if v4_file.suffix not in v4_extensions:
                    continue
                if v4_rel.parts[0] == "pilot" and "cache" in v4_rel.parts:
                    continue
                if (
                    v4_file.suffix == ".npz"
                    and not v4_file.with_suffix(".json").is_file()
                ):
                    continue
                v4_archive.write(v4_file, v4_rel.as_posix())
    with ZipFile(v4_staging) as v4_review:
        if v4_review.testzip() is not None:
            raise ValueError("Archive verification failed.")
        v4_arrays = [f for f in v4_review.namelist() if f.endswith(".npz")]
    v4_staging.replace(v4_zip)
finally:
    v4_staging.unlink(missing_ok=True)

print("Full runs", len(v4_bindings), "| Cached blocks and fits", len(v4_arrays))
print("Download privately and attach to the new notebook", v4_zip)
v4_link = (
    v4_zip.relative_to(Path.cwd()) if v4_zip.is_relative_to(Path.cwd()) else v4_zip
)
display(FileLink(str(v4_link)))
