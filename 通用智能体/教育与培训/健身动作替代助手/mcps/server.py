"""Select alternatives that preserve a movement pattern and explicit constraints."""

import argparse
from copy import deepcopy
import json


EXERCISES = [
    {"id": "wall_push", "name": "靠墙俯卧撑", "pattern": "push", "equipment": ["wall"], "tags": ["hand_support"], "cue": "选择可控倾斜角度，缓慢推离墙面。"},
    {"id": "floor_push", "name": "跪姿俯卧撑", "pattern": "push", "equipment": [], "tags": ["floor", "hand_support"], "cue": "在舒适范围屈伸手臂，保持躯干稳定。"},
    {"id": "floor_press", "name": "哑铃地板卧推", "pattern": "push", "equipment": ["dumbbell"], "tags": ["floor"], "cue": "用可控重量，缓慢放下肘部。"},
    {"id": "standing_press", "name": "哑铃站姿推举", "pattern": "push", "equipment": ["dumbbell"], "tags": ["overhead"], "cue": "在可控范围举起重量，保持呼吸。"},
    {"id": "db_row", "name": "哑铃俯身划船", "pattern": "pull", "equipment": ["dumbbell"], "tags": [], "cue": "髋部折叠，肘部向后，避免借力甩动。"},
    {"id": "band_row", "name": "坐姿脚底绕带划船", "pattern": "pull", "equipment": ["band"], "tags": ["floor"], "cue": "确认弹力带完好、绕脚稳定，再缓慢拉动。"},
    {"id": "squat", "name": "自重浅蹲", "pattern": "squat", "equipment": [], "tags": [], "cue": "选择舒适深度，控制下蹲和站起。"},
    {"id": "goblet", "name": "哑铃抱胸蹲", "pattern": "squat", "equipment": ["dumbbell"], "tags": [], "cue": "先用可控重量确认动作，再调整深度。"},
    {"id": "hinge", "name": "徒手髋铰链", "pattern": "hinge", "equipment": [], "tags": [], "cue": "髋部向后，背部保持舒适中立。"},
    {"id": "deadlift", "name": "轻哑铃髋铰链", "pattern": "hinge", "equipment": ["dumbbell"], "tags": [], "cue": "从轻重量开始，让重量靠近身体。"},
    {"id": "dead_bug", "name": "仰卧死虫式", "pattern": "core", "equipment": [], "tags": ["floor"], "cue": "缓慢交替移动手脚，选择可控幅度。"},
    {"id": "carry", "name": "单手轻哑铃提握慢走", "pattern": "carry", "equipment": ["dumbbell"], "tags": [], "cue": "清理路线，轻重量慢走，保持躯干稳定。"},
]
PATTERNS = {"push", "pull", "squat", "hinge", "core", "carry"}
EQUIPMENT = {"wall", "dumbbell", "band"}
CONSTRAINTS = {"no_floor": "floor", "no_overhead": "overhead", "no_hand_support": "hand_support"}


def tokens(value, allowed, label):
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a comma-separated string.")
    result = {item.strip() for item in value.split(",") if item.strip()}
    if result - allowed:
        raise ValueError(f"Unsupported {label}: {sorted(result - allowed)}")
    return result


def find_fitness_alternatives(pattern: str, equipment: str = "", constraints: str = "") -> dict:
    """Find same-pattern exercises from a small curated catalogue.
    pattern: push/pull/squat/hinge/core/carry. equipment: comma-separated
    wall,dumbbell,band. constraints: no_floor,no_overhead,no_hand_support.
    These are movement preferences. Return no_match when none fit.
    """
    if not isinstance(pattern, str) or pattern not in PATTERNS:
        raise ValueError("Choose a supported movement pattern.")
    available = tokens(equipment, EQUIPMENT, "equipment")
    excluded = {CONSTRAINTS[key] for key in tokens(constraints, set(CONSTRAINTS), "constraints")}
    candidates = [row for row in EXERCISES if row["pattern"] == pattern]
    accepted, rejected = [], []
    for row in candidates:
        missing = sorted(set(row["equipment"]) - available)
        conflicts = sorted(set(row["tags"]) & excluded)
        if missing or conflicts:
            rejected.append({"id": row["id"], "name": row["name"], "missing_equipment": missing, "excluded_tags": conflicts})
        else:
            accepted.append(deepcopy(row))
    return {"status": "matched" if accepted else "no_match", "pattern": pattern,
            "alternatives": accepted, "rejected": rejected,
            "note": "目录覆盖有限。替代时重新选择可控负荷与幅度，疼痛或明显不适时停止当前运动。"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern")
    parser.add_argument("--equipment", default="")
    parser.add_argument("--constraints", default="")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8097)
    args = parser.parse_args()
    if args.pattern:
        print(json.dumps(find_fitness_alternatives(args.pattern, args.equipment, args.constraints), ensure_ascii=False, indent=2))
    else:
        from fastmcp import FastMCP

        server = FastMCP("fitness-exercise-alternatives")
        server.tool(find_fitness_alternatives)
        server.run(transport="streamable-http", host=args.host, port=args.port, stateless_http=True)
