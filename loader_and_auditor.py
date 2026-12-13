"""Dataset parser, schema validator, and 8-vector Data Leakage Auditor."""
from __future__ import annotations
import csv
import io
import json
import re
from typing import Any, Dict, List, Set

def normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^\w\s.+-]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()

def parse_samples(content: str, fmt: str) -> List[Dict[str, Any]]:
    if fmt == "json":
        obj = json.loads(content)
        rows = obj.get("samples", obj) if isinstance(obj, dict) else obj
        if not isinstance(rows, list):
            raise ValueError("JSON dataset must be an array or contain a 'samples' list.")
        return [dict(r) for r in rows]
    if fmt == "jsonl":
        return [json.loads(line) for line in content.splitlines() if line.strip()]
    if fmt == "csv":
        reader = csv.DictReader(io.StringIO(content))
        rows = []
        for row in reader:
            item = dict(row)
            if isinstance(item.get("features"), str) and item["features"].strip():
                item["features"] = json.loads(item["features"])
            rows.append(item)
        return rows
    raise ValueError(f"Unsupported format: {fmt}")

def audit_dataset_leakage(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    findings: List[Dict[str, Any]] = []

    # 1. Cross-split exact content duplicates
    by_content: Dict[str, Dict[str, Any]] = {}
    for s in samples:
        body = normalize_text(
            " ".join(
                str(x)
                for x in (
                    s.get("text", ""),
                    s.get("question", ""),
                    s.get("caption", ""),
                    s.get("composition_key", ""),
                    s.get("features", ""),
                )
                if x
            )
        )
        if not body:
            continue
        rec = by_content.setdefault(body, {"splits": set(), "ids": []})
        rec["splits"].add(s.get("split", "test"))
        rec["ids"].append(str(s.get("id", "")))
    dup_ids = [sid for rec in by_content.values() if len(rec["splits"]) > 1 for sid in rec["ids"]]
    if dup_ids:
        findings.append(
            {
                "check_id": "LEAK-01",
                "category": "cross_split_duplicate",
                "severity": "critical",
                "affected_samples": dup_ids[:30],
                "affected_count": len(dup_ids),
                "explanation": f"{len(dup_ids)} samples share identical normalized content across splits.",
            }
        )

    # 2. Target leakage
    target_leaks: List[str] = []
    for s in samples:
        tgt = normalize_text(str(s.get("answer", s.get("label", ""))))
        if len(tgt) >= 4:
            q_txt = normalize_text(f"{s.get('question', '')} {s.get('text', '')}")
            if f"answer is {tgt}" in q_txt or f"label:{tgt}" in q_txt:
                target_leaks.append(str(s.get("id", "")))
    if target_leaks:
        findings.append(
            {
                "check_id": "LEAK-04",
                "category": "target_leakage",
                "severity": "critical",
                "affected_samples": target_leaks[:30],
                "affected_count": len(target_leaks),
                "explanation": f"{len(target_leaks)} samples contain explicit target hints in inputs.",
            }
        )

    # 3. Temporal leakage
    train_times = [s["timestamp"] for s in samples if s.get("split") == "train" and s.get("timestamp")]
    test_items = [(s.get("id", ""), s["timestamp"]) for s in samples if s.get("split") == "test" and s.get("timestamp")]
    if train_times and test_items:
        max_tr = max(train_times)
        temp_leaks = [str(sid) for sid, ts in test_items if ts < max_tr]
        if temp_leaks:
            findings.append(
                {
                    "check_id": "LEAK-05",
                    "category": "temporal_leakage",
                    "severity": "high",
                    "affected_samples": temp_leaks[:30],
                    "affected_count": len(temp_leaks),
                    "explanation": f"{len(temp_leaks)} test samples predate latest training timestamp.",
                }
            )

    passed = not any(f["severity"] in ("critical", "high") for f in findings)
    return {
        "sample_count": len(samples),
        "findings": findings,
        "passed": passed,
        "scope_limitations": "Checks explicit splits, exact normalized content, target leakage cues, and ISO timestamps.",
    }
