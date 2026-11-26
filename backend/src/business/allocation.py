"""Reserve maintenance windows within one technician's shift.

已签发的停用时段按分钟窗口固定保留，重算本班时原样沿用、不重复占用分钟；
其余点位按原优先级排进容量容得下的连续空档，排不进的点位整体转下一班。
"""

from .work_order import PRIORITIES

# 结果行中标记停用预留来源。
RETAINED = "沿用已签发"
REARRANGED = "改排"
CARRIED = "转下一班"
MANUAL = "人工估时"


def queue_order(row: dict) -> tuple:
    return PRIORITIES.index(row["priority"]), -row["idle_days"], row["sample_id"]


def merge_windows(windows: list[dict]) -> list[tuple[int, int]]:
    """把已签发窗口合并成互不重叠、按起点排序的占用区间。"""
    intervals = sorted((int(item["start"]), int(item["end"])) for item in windows)
    merged: list[tuple[int, int]] = []
    for start, end in intervals:
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def free_gaps(occupied: list[tuple[int, int]], capacity: int) -> list[list[int]]:
    """由占用区间推出班次内的连续空档，每个空档用 [起点, 末端] 表示并可原地消费。"""
    gaps: list[list[int]] = []
    cursor = 0
    for start, end in occupied:
        if start > cursor:
            gaps.append([cursor, start])
        cursor = max(cursor, end)
    if cursor < capacity:
        gaps.append([cursor, capacity])
    return gaps


def _slot_text(start: int, end: int) -> str:
    return f"{start}–{end} 分"


def reserve_shift(
    rows: list[dict],
    forecasts: list[dict],
    capacity: int,
    retained: list[dict] | None = None,
) -> tuple[list[dict], int, int]:
    """按优先级把待排点位塞进连续空档。

    retained 为已签发停用时段（含起止分钟与工单号），其占用的分钟在本次预留中
    原样扣除；同一批数据重跑时已签发窗口不会被二次计入。
    返回 (结果行, 排入点数, 本次新占用分钟)。
    """
    retained = retained or []
    occupied = merge_windows(retained)
    retained_ids = {item["sample_id"] for item in retained}
    gaps = free_gaps(occupied, capacity)
    used = 0
    assigned_count = 0
    blocked = False
    decisions: list[dict] = []

    retained_lookup = {item["sample_id"]: item for item in retained}
    for row, forecast in zip(rows, forecasts):
        sample_id = row["sample_id"]
        if sample_id in retained_ids:
            window = retained_lookup[sample_id]
            decisions.append(
                {
                    "sample_id": sample_id,
                    "site": row["site"],
                    "priority": row["priority"],
                    "fixture": forecast["fixture"],
                    "estimate": forecast["estimate"],
                    "reserve": int(window["end"]) - int(window["start"]),
                    "shift_offset": _slot_text(int(window["start"]), int(window["end"])),
                    "decision": RETAINED,
                    "manual": forecast["manual"],
                }
            )
            continue

        reserve = forecast["reserve"]
        if forecast["manual"] or reserve is None:
            decisions.append(
                {
                    "sample_id": sample_id,
                    "site": row["site"],
                    "priority": row["priority"],
                    "fixture": forecast["fixture"],
                    "estimate": forecast["estimate"],
                    "reserve": None,
                    "shift_offset": "未排时段",
                    "decision": MANUAL,
                    "manual": True,
                }
            )
            # 人工估时点位不进入机器队列，也不阻断后续点位按优先级填空档。
            continue

        placement = None
        if not blocked:
            for gap in gaps:
                if gap[1] - gap[0] >= reserve:
                    placement = gap
                    break
        if placement is None:
            decisions.append(
                {
                    "sample_id": sample_id,
                    "site": row["site"],
                    "priority": row["priority"],
                    "fixture": forecast["fixture"],
                    "estimate": forecast["estimate"],
                    "reserve": reserve,
                    "shift_offset": "未排时段",
                    "decision": CARRIED + (" · 保留优先顺序" if blocked else " · 无容得下的连续空档"),
                    "manual": False,
                }
            )
            blocked = True
            continue

        start = placement[0]
        placement[0] += reserve
        used += reserve
        assigned_count += 1
        decisions.append(
            {
                "sample_id": sample_id,
                "site": row["site"],
                "priority": row["priority"],
                "fixture": forecast["fixture"],
                "estimate": forecast["estimate"],
                "reserve": reserve,
                "shift_offset": _slot_text(start, start + reserve),
                "decision": REARRANGED,
                "manual": False,
            }
        )

    return decisions, assigned_count, used
