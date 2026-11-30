"""Check the files listed in major-revision/ontology/FREEZE.log against their SHA-256 hashes.

Usage: python verify_freeze.py
analyze_v2.py is expected to differ: FREEZE.log records a post-freeze, scoring-only
extension of that file (no change to routing outputs or to any other frozen file).
"""
import hashlib
from pathlib import Path

MR = Path(__file__).resolve().parent / "major-revision"
POST_FREEZE = {"experiments/analyze_v2.py"}

ok = True
for line in (MR / "ontology" / "FREEZE.log").read_text(encoding="utf-8").splitlines():
    parts = line.split()
    if len(parts) != 2 or len(parts[0]) != 64:
        continue
    expected, rel = parts
    actual = hashlib.sha256((MR / rel).read_bytes()).hexdigest()
    if actual == expected:
        status = "OK"
    elif rel in POST_FREEZE:
        status = "CHANGED (documented post-freeze scoring extension)"
    else:
        status, ok = "MISMATCH", False
    print(f"{status:<52} {rel}")
print("\nAll frozen routing inputs match." if ok else "\nUndocumented mismatch found.")
