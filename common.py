"""Load requests and validate or compare generated tokens."""
import hashlib
import json
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load_requests(path):
    rows = []
    seen = set()
    for number, line in enumerate(Path(path).read_text().split("\n"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        key = row.get("request_id")
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError(f"Line {number}: request_id must be unique and nonempty")
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"Line {number}: messages must be a nonempty list")
        for message in messages:
            if message.get("role") not in {"system", "user", "assistant"} or not isinstance(message.get("content"), str):
                raise ValueError(f"Line {number}: invalid message")
        if "max_new_tokens" in row and (type(row["max_new_tokens"]) is not int or row["max_new_tokens"] < 1):
            raise ValueError(f"Line {number}: max_new_tokens must be positive")
        seen.add(key)
        rows.append(row)
    if not rows:
        raise ValueError("Empty request file")
    return rows


def continuation(full_ids, prompt_ids, limit, stop_ids):
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("Backend did not return the expected prompt prefix")
    out = full_ids[len(prompt_ids):]
    if len(out) > limit:
        raise ValueError("Backend exceeded max_new_tokens")
    for i, token in enumerate(out):
        if token in stop_ids:
            if i != len(out) - 1:
                raise ValueError("Backend emitted tokens after EOS")
            return out, "eos"
    if len(out) != limit:
        raise ValueError("Backend stopped before EOS or length limit")
    return out, "max_tokens"


def compare_rows(baseline, candidate):
    def index(rows):
        result = {}
        for row in rows:
            key = (row["request_id"], row["repeat"])
            if key in result:
                raise ValueError(f"Duplicate result: {key}")
            result[key] = row
        return result
    a, b = index(baseline), index(candidate)
    reports = []
    for key in sorted(a.keys() | b.keys()):
        left, right = a.get(key), b.get(key)
        if left is None or right is None:
            reports.append({"key": key, "passed": False, "reason": "missing result"})
            continue
        same_settings = all(left.get(k) == right.get(k) for k in
                            ("comparison_hash", "prompt_token_ids", "max_new_tokens", "stop_ids"))
        x, y = left.get("output_token_ids", []), right.get("output_token_ids", [])
        mismatch = next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), None)
        if mismatch is None and len(x) != len(y):
            mismatch = min(len(x), len(y))
        passed = bool(same_settings and not left.get("error") and not right.get("error") and mismatch is None and x)
        reports.append({"key": key, "passed": passed, "settings_match": same_settings,
                        "first_mismatch": mismatch, "baseline_error": left.get("error"),
                        "candidate_error": right.get("error"),
                        "speedup": left["generation_wall_s"] / right["generation_wall_s"] if passed else None})
    return {"passed": bool(reports) and all(r["passed"] for r in reports), "requests": reports}
