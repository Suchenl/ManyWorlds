#!/usr/bin/env python3
"""Create per-annotator access tokens for the frozen final human audit (run ONLY on the server).

    python scripts/audit/issue_review_codes.py --out outputs/tmp/human_calib_f2

Creates <out>/access_codes.json with owner-only permissions. Never commit this file.
Send each code privately to its assigned reviewer; the two codes must remain distinct.
"""
from __future__ import annotations
import argparse
import json
import os
import secrets
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="outputs/tmp/human_calib_f2")
    args = ap.parse_args()
    p = Path(args.out) / "access_codes.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    codes = {"A1": secrets.token_urlsafe(18),
             "A2": secrets.token_urlsafe(18),
             "TEST": secrets.token_urlsafe(18)}
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        fd = os.open(p, flags, 0o600)
    except FileExistsError:
        raise SystemExit(f"{p} already exists; refusing to replace active reviewer codes")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(codes, f, indent=2)
        f.write("\n")
    print("Private study access codes (distribute individually; not for git/logging):")
    for name, code in codes.items():
        print(f"  {name}: {code}")
    print(f"Saved locally to {p} (permissions 0600)")

if __name__ == "__main__":
    main()
