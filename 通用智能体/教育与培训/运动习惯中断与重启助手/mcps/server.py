"""Review observed habit slots and explain barriers with concrete fallback actions."""

import argparse
from collections import Counter
from datetime import date, timedelta
import json
from pathlib import Path


FALLBACKS = {
    "time": "如果原时段被占用，那么选择预先约定的较短活动或下一可行时段。",
    "weather": "如果户外条件不适合，那么选择已确认可行的室内活动。",
    "equipment": "如果器材不可用，那么从已掌握的替代活动中选择。",
    "motivation": "如果难以开始，那么先完成自己可接受的最小一步，并记录感受。",
    "discomfort": "出现疼痛或明显不适时，暂停相关活动，并咨询合适专业人员。",
    "other": "如果障碍仍不明确，那么先补充当时的条件，再决定如何调整。",
}


def parse_local_date(value, label):
    if not isinstance(value, str) or len(value) != 10:
        raise ValueError(label + " must be YYYY-MM-DD text.")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ValueError(label + " must be a valid YYYY-MM-DD date.") from None


def parse_record_array(value, label, limit, maximum):
    if not isinstance(value, str) or len(value) > limit:
        raise ValueError(label + " must be a bounded JSON-encoded array string.")
    try:
        data = json.loads(value, parse_constant=lambda token: (_ for _ in ()).throw(ValueError("Non-finite JSON number.")))
    except (ValueError, TypeError):
        raise ValueError(label + " must contain valid JSON; serialize arrays with json.dumps.") from None
    if not isinstance(data, list) or len(data) > maximum:
        raise ValueError(label + " must be an array with at most " + str(maximum) + " records.")
    return data


def review_fitness_habit(checkins: str, as_of: str, days: int = 14) -> dict:
    """Review habit slot JSON in the days ending on as_of (inclusive), using local dates.
    Each row needs id,date,status(completed/missed/unknown/planned_rest).
    A missed row may have reason=time/weather/equipment/motivation/discomfort/other.
    Unknown and rest entries stay outside the observed completion-rate denominator.
    """
    end = parse_local_date(as_of, "as_of")
    if type(days) is not int or not 1 <= days <= 90:
        raise ValueError("days must be an integer from 1 to 90.")
    start = end - timedelta(days=days - 1)
    data = parse_record_array(checkins, "checkins", 200_000, 1000)
    unique, duplicates = {}, []
    for row in data:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise ValueError("Each entry needs a nonempty string id.")
        identifier = row["id"]
        if identifier in unique:
            if unique[identifier] != row:
                raise ValueError(f"Conflicting duplicate entry: {identifier}")
            duplicates.append(identifier)
        unique[identifier] = row
    counts = Counter(completed=0, missed=0, unknown=0, planned_rest=0)
    reasons = Counter()
    included, excluded = [], []
    for identifier, row in sorted(unique.items()):
        day = parse_local_date(row.get("date"), "entry " + identifier + " date")
        if not start <= day <= end:
            excluded.append(identifier)
            continue
        status = row.get("status")
        if not isinstance(status, str) or status not in counts:
            raise ValueError("entry " + identifier + " status must be completed, missed, unknown or planned_rest.")
        reason = row.get("reason", "other")
        if status == "missed" and (not isinstance(reason, str) or reason not in FALLBACKS):
            raise ValueError("entry " + identifier + " reason must be a supported missed-entry reason.")
        counts[status] += 1
        included.append(identifier)
        if status == "missed":
            reasons[reason] += 1
    known = counts["completed"] + counts["missed"]
    barriers = [{"reason": reason, "count": count, "fallback": FALLBACKS[reason]}
                for reason, count in sorted(reasons.items(), key=lambda item: (-item[1], item[0]))]
    return {
        "start_date": start.isoformat(), "as_of": end.isoformat(), "counts": dict(counts),
        "known_opportunities": known,
        "observed_completion_percent": round(100 * counts["completed"] / known, 1) if known else None,
        "barriers": barriers, "included_ids": included, "excluded_ids": excluded,
        "duplicate_ids": sorted(set(duplicates)),
        "note": "完成率只描述已知计划记录。备选动作需本人确认，按当前能力恢复安排。",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkins", type=Path)
    parser.add_argument("--as-of")
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    args = parser.parse_args()
    if args.checkins:
        if not args.as_of:
            parser.error("Provide --as-of.")
        print(json.dumps(review_fitness_habit(args.checkins.read_text(encoding="utf-8-sig"), args.as_of, args.days), ensure_ascii=False, indent=2))
    else:
        from fastmcp import FastMCP

        server = FastMCP("fitness-habit-restart")
        server.tool(review_fitness_habit)
        server.run(transport="streamable-http", host=args.host, port=args.port, stateless_http=True)
