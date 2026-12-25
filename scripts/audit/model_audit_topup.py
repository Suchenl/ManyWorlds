#!/usr/bin/env python3
"""Instruction for the items of one batch that have no valid answer yet (after a judge subagent died mid-batch).

    python scripts/audit/model_audit_topup.py outputs/tmp/model_audit400 opus55 b005 [--out-dir /tmp/ma400]
Prints the item count and the instruction path; answers go to <audit>/raw/<auditor>/<batch>.rK.jsonl, which
model_audit.py collect merges (first valid answer per item wins).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_audit as m  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("audit_dir")
ap.add_argument("auditor")
ap.add_argument("batch")
ap.add_argument("--out-dir", default="/tmp/ma400")
a = ap.parse_args()
audit = Path(a.audit_dir).absolute()
done = set()
for f in (audit / "raw" / a.auditor).glob(f"{a.batch}*.jsonl"):
    for line in f.read_text().splitlines():
        d = m.parse_line(line)
        if d and not d["_invalid"]:
            done.add(d["item"])
items = [x for x in json.loads((audit / "batches" / f"{a.batch}.json").read_text()) if x["item"] not in done]
k = 2
while (audit / "raw" / a.auditor / f"{a.batch}.r{k}.jsonl").exists():
    k += 1
name = f"{a.batch}.r{k}"
Path(a.out_dir).mkdir(parents=True, exist_ok=True)
dst = Path(a.out_dir) / f"{a.auditor}_{name}.txt"
dst.write_text(m.instruction(audit, name, a.auditor, items))
print(len(items), dst)
