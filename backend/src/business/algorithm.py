"""Validate imported work orders and produce one replayable maintenance queue."""

from math import isfinite

from .allocation import RETAINED, queue_order, reserve_shift
from .work_order import ACCESS_TYPES, FIXTURES, GRADES, HARDNESS_BANDS, PRIORITIES
from .estimator import DurationFit


COHORTS = ("训练", "校准", "核验", "待派")
CATEGORY_FIELDS = {
    "cohort": COHORTS,
    "fixture": FIXTURES,
    "hardness_band": HARDNESS_BANDS,
    "access": ACCESS_TYPES,
    "priority": PRIORITIES,
}


def _partition(rows: list[dict]) -> dict[str, list[dict]]:
    groups = {key: [] for key in COHORTS}
    unique_ids = set()
    for row in rows:
        key = row["sample_id"]
        if key in unique_ids:
            raise ValueError(f"工单号 {key} 重复。")
        unique_ids.add(key)
        if any(row[field] not in allowed for field, allowed in CATEGORY_FIELDS.items()):
            raise ValueError(f"{key} 的样本用途、设备类型或巡检分级无法识别。")
        if row["scale_grade"] not in GRADES or row["outlets"] not in range(1, 7) or not 1 <= row["idle_days"] <= 365:
            raise ValueError(f"{key} 的出水口数、维护间隔或目视垢级超出允许范围。")

        group = row["cohort"]
        minutes = row.get("actual_minutes")
        if group == "待派":
            # 待派行允许携带实际时长：迟到的完工记录补齐后，该点视为已完工，重算本班。
            if minutes is not None and (not isfinite(minutes) or not 1 <= minutes <= 720):
                raise ValueError(f"{key} 补齐的实际停用时间需在 1 到 720 分钟之间。")
        elif minutes is None or not isfinite(minutes) or not 1 <= minutes <= 720:
            raise ValueError(f"{key} 是完工工单，需填写 1 到 720 分钟的实际停用时间。")
        groups[group].append(row)
    return groups


def _retained_windows(pending_rows: list[dict], prior: list[dict] | None) -> list[dict]:
    """从已签发的历史结果中提取仍在本班待派名单内的停用时段。

    已签发时段照旧保留；已完工补齐或移出待派名单的签发记录不再占用本班。
    窗口分钟以历史结果为准，重跑同一批数据时不会重复占用。
    """
    if not prior:
        return []
    candidate_ids = {row["sample_id"] for row in pending_rows}
    windows: list[dict] = []
    for item in prior:
        if item.get("decision") != RETAINED and item.get("retained") is not True:
            continue
        if item["sample_id"] not in candidate_ids:
            continue
        start, end = _parse_offset(item.get("shift_offset", ""))
        if start is None:
            continue
        windows.append(
            {
                "sample_id": item["sample_id"],
                "start": start,
                "end": end,
                "reserve": end - start,
            }
        )
    return windows


def _parse_offset(text: str) -> tuple[int | None, int | None]:
    try:
        start_text, end_text = text.replace(" 分", "").split("–")
        return int(start_text), int(end_text)
    except (ValueError, AttributeError):
        return None, None


def analyze(rows: list[dict], parameter: float, prior_result: dict | None = None) -> dict:
    if not isfinite(parameter) or not 30 <= parameter <= 720 or parameter != int(parameter):
        raise ValueError("班次容量需填写 30 到 720 之间的整数分钟数。")
    capacity = int(parameter)
    groups = _partition(rows)

    # 迟到完工记录：待派行补齐实际时长后视为已完工，只参与本班重算的进度核对，
    # 不再排入停用队列；同一批数据重跑不重复占用分钟。
    completed = [row for row in groups["待派"] if row.get("actual_minutes") is not None]
    pending = [row for row in groups["待派"] if row.get("actual_minutes") is None]
    candidates = sorted(pending, key=queue_order)
    if not candidates and not completed:
        raise ValueError("请至少填写一条带优先级的待派工单。")

    fit = DurationFit.train(groups["训练"], groups["校准"], groups["核验"])
    retained = _retained_windows(candidates, (prior_result or {}).get("rows"))
    retained_minutes = sum(item["end"] - item["start"] for item in retained)
    if retained_minutes > capacity:
        raise ValueError(
            f"已签发停用时段合计 {retained_minutes} 分钟，超出本班可用 {capacity} 分钟，"
            "请先调整已签发窗口或扩大本班容量。"
        )
    forecasts = fit.forecasts(candidates)
    decisions, assigned, used = reserve_shift(candidates, forecasts, capacity, retained)
    remainder = capacity - retained_minutes - used

    completed_rows = [
        {
            "sample_id": row["sample_id"],
            "site": row["site"],
            "priority": row["priority"],
            "fixture": row["fixture"],
            "estimate": None,
            "reserve": int(row["actual_minutes"]),
            "shift_offset": "已完工",
            "decision": "完工补齐 · 不占本班",
            "manual": False,
        }
        for row in sorted(completed, key=queue_order)
    ]
    ordered = completed_rows + decisions

    manual_points = [row["sample_id"] for row in ordered if row.get("manual")]
    audit_coverage = f"{fit.audit_upper_covered}/{fit.audit_count}"
    supported = [item for item in fit.calibrations if item.supported]
    fixture_lines = [
        f"{item.fixture}：校准 {item.calibration_size} 条，缓冲 {item.buffer:.1f} 分钟，"
        f"核验覆盖 {item.audit_covered}/{item.audit_count}"
        for item in supported
    ]
    unsupported_lines = [f"{item.fixture}（{item.reason}）" for item in fit.calibrations if not item.supported]

    metrics = [
        {"label": "本班安排（改排）", "value": assigned},
        {"label": "沿用已签发（点）", "value": len(retained)},
        {"label": "转下一班", "value": sum(1 for row in decisions if row["decision"].startswith("转下一班"))},
        {"label": "待人工估时", "value": len(manual_points)},
        {"label": "本班剩余分钟", "value": remainder},
        {"label": "独立核验 MAE（分钟）", "value": None if not supported else round(fit.audit_mae, 2)},
        {"label": "独立核验上界覆盖", "value": "—" if not supported else audit_coverage},
    ]

    notes = [
        f"使用 {len(groups['训练'])} 条完工工单按饮水点整组划分拟合，校准与核验不与训练点重叠。",
        "90% 工时上界按机型分别校准：" + ("；".join(fixture_lines) if fixture_lines else "无机型样本达到校准门槛。"),
    ]
    if unsupported_lines:
        notes.append("以下机型样本撑不起上界，未占用机器预留，留待人工估时：" + "；".join(unsupported_lines) + "。")
    if retained:
        notes.append(
            f"已签发停用时段照旧保留 {len(retained)} 处、{retained_minutes} 分钟；"
            "其余点位按原优先级排进容得下的连续空档，重跑同一批不重复占用分钟。"
        )
    else:
        notes.append("本班无已签发停用时段，全部待派点按原优先级排入连续空档。")
    if completed:
        notes.append(f"补齐迟到完工记录 {len(completed)} 处，已完工点位不再占用本班分钟。")
    notes.append(
        "独立核验"
        + ("" if not supported else f"中可支撑机型有 {audit_coverage} 处实际时间落在预留上界内。")
        + "预留上界用于单处排班，整班能否按时完成需结合进场情况确认。"
    )
    notes.append("时间从本班第一项维修开始累计。班次余量已预先扣除行程、交班和常规巡检。")

    return {
        "summary": (
            f"{len(ordered)} 处饮水点中，{assigned} 处改排本班、{len(retained)} 处沿用已签发，"
            f"本次新预留 {used} 分钟。"
        ),
        "metrics": metrics,
        "rows": ordered,
        "notes": notes,
        "fixture_calibration": [
            {
                "fixture": item.fixture,
                "supported": item.supported,
                "buffer": None if item.buffer is None else round(item.buffer, 1),
                "calibration_size": item.calibration_size,
                "audit_count": item.audit_count,
                "audit_covered": item.audit_covered,
                "audit_coverage": None if item.audit_coverage is None else round(item.audit_coverage, 4),
                "reason": item.reason,
            }
            for item in fit.calibrations
        ],
        "retained_windows": retained,
        "manual_points": manual_points,
    }
