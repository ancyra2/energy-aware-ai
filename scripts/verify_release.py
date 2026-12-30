"""Read-only verification of one extracted distribution. Standard library only."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not __debug__:
    raise RuntimeError("Run with assertions enabled")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_inventory(root):
    manifest = root / "SHA256SUMS.txt"
    actual = set()
    for path in root.rglob("*"):
        if path.is_symlink() or path.is_junction():
            raise ValueError("Links are outside the inventory contract")
        if path.is_file() and path != manifest:
            actual.add(path.relative_to(root).as_posix())
    entries = {}
    for line in manifest.read_text(encoding="utf8").splitlines():
        expected, name = line.split("  ", 1)
        if name in entries or name not in actual:
            raise ValueError("Duplicate or unknown manifest entry")
        entries[name] = expected
    if set(entries) != actual:
        raise ValueError("Incomplete inventory")
    for name, expected in entries.items():
        if digest(root / name) != expected:
            raise ValueError(f"Content mismatch in {name}")
    print(f"Verified {len(actual)} files against SHA256SUMS.txt")


if __name__ == "__main__":
    verify_inventory(ROOT)
