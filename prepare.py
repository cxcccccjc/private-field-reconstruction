"""Build a local replay directory from the numerical bundle and this checkout."""

from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
# The original research archive and the separate data-only copy have the
# same numerical members. Source files from archives are never executed.
ARCHIVES = {
    "fa43a13c7a650704052e73b5117b7aaeba60abe1f841c001f4f7ef56dce8c8cb",
    "32b9d8949f67098c434540b373555e3a664e8e0633257e690242b053ba97a638",
}


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def is_input(name: str) -> bool:
    if name.startswith("audit/") or "/" not in name:
        return False
    if name.split("/", 1)[0] not in {"study", "external", "extra", "expected"}:
        return False
    if name.endswith(
        ("/README.md", "/requirements.txt", "/SHA256SUMS.txt", "/pinned_authors.json")
    ):
        return False
    return name == "extra/ETT-LICENSE" or Path(name).suffix.lower() in {
        ".md",
        ".txt",
        ".sha256",
        ".npz",
        ".npy",
        ".json",
        ".csv",
        ".gz",
        ".pt",
        ".tex",
        ".zip",
    }


def safe_target(base: Path, name: str) -> Path:
    dest = (base / name).resolve()
    if not dest.is_relative_to(base) or dest == base or dest.exists():
        raise ValueError(f"Unsafe or duplicate path {name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest


def prepare(archive: Path, destination: Path) -> None:
    dest = destination.resolve()
    if dest.exists():
        raise FileExistsError(f"Use a new run directory. Already exists: {dest}")
    digest_in = digest(archive)
    if digest_in not in ARCHIVES:
        raise ValueError("Use the matching PCFR numerical bundle. Unknown SHA-256: " + digest_in)
    dest.mkdir(parents=True)
    copied = 0
    with ZipFile(archive) as z:
        for item in z.infolist():
            if not item.is_dir() and is_input(item.filename):
                safe_target(dest, item.filename).write_bytes(z.read(item))
                copied += 1
    if copied != 1707:
        raise ValueError(f"Unexpected number of data members: {copied}")
    sources = json.loads((ROOT / "config" / "sources.json").read_text(encoding="utf-8"))
    for src, destinations in sources.items():
        file = (ROOT / src).resolve()
        if not file.is_relative_to(ROOT):
            raise ValueError(f"Invalid source file {src}")
        for dst in destinations:
            copyfile(file, safe_target(dest, dst))
    from source_checks import check_registered

    for branch in ["extra", "external"]:
        for lock in ["contract.json", "authors_contract.json"]:
            data = json.loads((dest / branch / lock).read_text(encoding="utf-8"))
            for name, expected in data["sha256"].items():
                if "/vendor/" not in name and (dest / branch / name).exists():
                    check_registered(dest / branch / name, expected)
    counts = 0
    with (dest / "SHA256SUMS.txt").open("w", encoding="utf-8", newline="\n") as out:
        for file in sorted(dest.rglob("*")):
            if file.is_file() and file != dest / "SHA256SUMS.txt":
                out.write(f"{digest(file)}  {file.relative_to(dest).as_posix()}\n")
                counts += 1
    print(f"Prepared {counts} files in {dest}")
    print("Run python run_replay.py inside this directory.")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "archive", type=Path, help="PCFR_inputs.zip or the matching PCFR_Reproduction.zip"
    )
    p.add_argument("destination", type=Path, help="New directory on a local disk")
    args = p.parse_args()
    prepare(args.archive, args.destination)


if __name__ == "__main__":
    main()
