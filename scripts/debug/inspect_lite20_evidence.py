from __future__ import annotations

import hashlib
import json
from pathlib import Path

root = Path("outputs/eval")
run_dir = root / "mmlong-lite20-combined-run-v1"
tasks = [json.loads(line) for line in (root / "mmlong-lite20-frozen-v1/tasks.jsonl").read_text(encoding="utf-8").splitlines()]

def get_turn(task_id):
    index = [i for i, task in enumerate(tasks) if task["task_id"] == task_id][0]
    digest = hashlib.sha256(task_id.encode()).hexdigest()[:12]
    data = json.loads((run_dir / "turns" / f"{index:06d}-{digest}.json").read_text(encoding="utf-8"))
    return data["result"]

for short_id in ("000221", "000448", "000451"):
    result = get_turn("mmlongbench-doc:" + short_id)
    ids = set(result.get("evidence_ids") or [])
    print("\n=== CITATIONS", short_id, "===")
    for context in result.get("task_contexts") or []:
        for row in context.get("evidence") or []:
            if row["evidence_id"] in ids:
                print(json.dumps({
                    "evidence_id": row["evidence_id"], "unit_id": row.get("unit_id"),
                    "page_numbers": row.get("page_numbers"), "derivation": row.get("derivation"),
                    "body_text": row.get("body_text"), "search_text": row.get("search_text"),
                }, ensure_ascii=False))

for short_id in ("000380", "000527", "000451"):
    result = get_turn("mmlongbench-doc:" + short_id)
    print("\n=== SYNTHESIS", short_id, "===")
    print(json.dumps(result.get("evidence_synthesis"), ensure_ascii=False, indent=2))
    print("FINAL ANSWER", result.get("answer"), result.get("error"))
    if short_id == "000527":
        ids = set(result.get("evidence_ids") or [])
        for context in result.get("task_contexts") or []:
            for row in context.get("evidence") or []:
                if row["evidence_id"] in ids:
                    print("SOURCE", row["evidence_id"], row.get("page_numbers"), (row.get("body_text") or row.get("search_text") or "")[:3000])
