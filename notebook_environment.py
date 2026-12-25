"""Provision the isolated runtime used by the standalone notebook."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


PIP_REQUIREMENT = "pip==25.2"
TESSERACT_VERSION = "5.3.0"
DEBIAN_TESSERACT_URL = "https://deb.debian.org/debian/pool/main/t/tesseract/"
TESSERACT_PACKAGES = {
    "tesseract-ocr_5.3.0-2_amd64.deb": (
        "311fed91c7311cfee54c28a0f21d700377b8131a9d114628d36d2563f99e1730"
    ),
    "libtesseract5_5.3.0-2_amd64.deb": (
        "19b1719f30235eaf209866b219d4dbdd4dddd813758a8d5b9715c78c40702ff1"
    ),
}
TESSERACT_FILES = {
    "usr/bin/tesseract": (
        "1e8c7ce7f27d2d1c902fb648efed443483f2a8fc7b60c48a5d3b61d647a2649e"
    ),
    "usr/lib/x86_64-linux-gnu/libtesseract.so.5.0.3": (
        "caf99587c86adceb8e082fabb99c6da69439c6e618a7f762107db1cb060ac901"
    ),
}


def isolated_subprocess_env() -> dict[str, str]:
    """Pass through runtime settings without inheriting Python search paths."""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["PYTHONNOUSERSITE"] = "1"
    return env


def provision_kaggle_tesseract(
    output_root: Path, env: dict[str, str]
) -> dict[str, str]:
    """Select the verified Debian Tesseract build for an x86-64 Kaggle run.

    Args:
        output_root: V4's writable output directory.
        env: Environment to extend for the workflow subprocess.

    Returns:
        A copy of the environment that selects the pinned executable.
    """
    root = output_root / "_assets" / "tesseract-5.3.0-amd64"
    root.mkdir(parents=True, exist_ok=True)
    bin_dir = root / "usr/bin"
    lib_dir = root / "usr/lib/x86_64-linux-gnu"
    soname = lib_dir / "libtesseract.so.5"
    library = lib_dir / "libtesseract.so.5.0.3"
    if not (
        all(
            _sha256_matches(root / name, sha)
            for name, sha in TESSERACT_FILES.items()
        )
        and soname.is_file()
        and soname.samefile(library)
    ):
        _extract_tesseract(root, env)

    selected = env.copy()
    for name, directory in (("PATH", bin_dir), ("LD_LIBRARY_PATH", lib_dir)):
        paths = selected.get(name, "").split(os.pathsep)
        selected[name] = os.pathsep.join(
            dict.fromkeys((str(directory), *filter(None, paths)))
        )
    binary = str(bin_dir / "tesseract")
    result = subprocess.run(
        [binary, "--version"], check=True, capture_output=True, text=True,
        env=selected, timeout=20,
    )
    version = result.stdout.partition("\n")[0]
    if version != f"tesseract {TESSERACT_VERSION}":
        raise RuntimeError(f"Unexpected Tesseract version: {version}")
    print(f"OCR runtime: {version}", flush=True)
    return selected


def _sha256_matches(path: Path, expected: str) -> bool:
    """Check that a provisioned file exists and matches its pinned digest."""
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def _extract_tesseract(root: Path, env: dict[str, str]) -> None:
    """Extract verified packages and publish the executable and shared library."""
    with TemporaryDirectory(dir=root, prefix=".setup-") as temporary:
        staging = Path(temporary)
        for name, expected in TESSERACT_PACKAGES.items():
            archive = root / name
            if not _sha256_matches(archive, expected):
                downloaded = staging / name
                with (
                    urlopen(DEBIAN_TESSERACT_URL + name, timeout=90) as response,
                    downloaded.open("wb") as stream,
                ):
                    shutil.copyfileobj(response, stream)
                if not _sha256_matches(downloaded, expected):
                    raise ValueError(f"SHA-256 mismatch for {name}.")
                downloaded.replace(archive)
            subprocess.run(
                ["dpkg-deb", "-x", str(archive), str(staging)],
                check=True,
                env=env,
            )
        if not all(
            _sha256_matches(staging / name, sha)
            for name, sha in TESSERACT_FILES.items()
        ):
            raise ValueError("SHA-256 mismatch in the extracted Tesseract files.")

        paths = (*TESSERACT_FILES, "usr/lib/x86_64-linux-gnu/libtesseract.so.5")
        for name in paths:
            destination = root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            (staging / name).replace(destination)


def provision_python(base_python: Path, source_root: Path) -> Path:
    """Install the declared requirements and return the environment's Python.

    Args:
        base_python: The notebook kernel's Python executable.
        source_root: Directory containing the verified notebook bundle.

    Returns:
        The Python executable in the isolated virtual environment.
    """
    environment = source_root.parent / f"_venv_{source_root.name}"
    executable = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    python = environment / executable
    env = isolated_subprocess_env()
    if not (environment / "pyvenv.cfg").is_file() or not python.is_file():
        subprocess.run(
            [
                str(base_python), "-I", "-m", "venv", "--without-pip",
                str(environment),
            ],
            check=True,
            env=env,
        )

    pip = [str(python), "-I", "-m", "pip"]
    if not _available([*pip, "--version"], env):
        _seed_pip(base_python, python, env)

    subprocess.run(
        [
            *pip, "install", "--disable-pip-version-check", PIP_REQUIREMENT,
            "-r", str(source_root / "requirements.txt"),
        ],
        check=True,
        env=env,
    )
    return python


def _available(command: list[str], env: dict[str, str]) -> bool:
    """Return whether an installer probe succeeds."""
    result = subprocess.run(command, capture_output=True, check=False, env=env)
    return result.returncode == 0


def _seed_pip(base_python: Path, python: Path, env: dict[str, str]) -> None:
    """Install pip into the target environment using an available installer."""
    base_pip = [str(base_python), "-I", "-m", "pip"]
    if _available([*base_pip, "--python", str(python), "--version"], env):
        command = [
            *base_pip, "--python", str(python), "install",
            "--disable-pip-version-check", PIP_REQUIREMENT,
        ]
    elif uv := shutil.which("uv"):
        command = [
            uv, "pip", "install", "--python", str(python), PIP_REQUIREMENT,
        ]
    else:
        command = [str(python), "-I", "-m", "ensurepip", "--upgrade"]

    try:
        subprocess.run(command, check=True, env=env)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            "V4 could not install pip in its isolated environment. Check Kaggle "
            "Internet access for package provisioning. If the kernel has no "
            "compatible pip or ensurepip, make uv available on PATH."
        ) from error
