"""End-to-end checks for per-fixture upper bounds, group splits and shift re-runs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.business.algorithm import analyze, _partition
from src.business.allocation import (
    CARRIED, MANUAL, REARRANGED, RETAINED, free_gaps, merge_windows, queue_order, reserve_shift,
)
from src.business.demo import COHORT_SITES, demo_rows
from src.business.estimator import (
    MIN_AUDIT_PER_FIXTURE, MIN_CALIBRATION_PER_FIXTURE, MIN_TRAIN_PER_FIXTURE,
    DurationFit, validate_site_groups,
)
from src.business.work_order import FIXTURES


def _completed(rows):
    groups = _partition(rows)
    return groups


def test_demo_split_by_site():
    rows = demo_rows()
    groups = _partition(rows)
    # No site appears in more than one completed cohort.
    for cohort in ("训练", "校准", "核验"):
        sites = {r["site"] for r in groups[cohort]}
        assert sites == set(COHORT_SITES[cohort]), cohort
    validate_site_groups(groups["训练"], groups["校准"], groups["核验"])
    # Every fixture clears the per-fixture sample floors in the demo data.
    for fixture in FIXTURES:
        assert sum(r["fixture"] == fixture for r in groups["训练"]) >= MIN_TRAIN_PER_FIXTURE
        assert sum(r["fixture"] == fixture for r in groups["校准"]) >= MIN_CALIBRATION_PER_FIXTURE
        assert sum(r["fixture"] == fixture for r in groups["核验"]) >= MIN_AUDIT_PER_FIXTURE


def test_cross_group_site_rejected():
    rows = demo_rows()
    groups = _partition(rows)
    bad = dict(groups["核验"][0])
    bad["site"] = groups["训练"][0]["site"]
    try:
        validate_site_groups(groups["训练"], groups["校准"], [bad])
    except ValueError as exc:
        assert "整组划分" in str(exc)
    else:
        raise AssertionError("cross-group site should be rejected")


def test_per_fixture_buffers_and_coverage():
    rows = demo_rows()
    groups = _partition(rows)
    fit = DurationFit.train(groups["训练"], groups["校准"], groups["核验"])
    assert set(fit.buffers) == set(FIXTURES)
    assert not fit.unsupported_fixtures
    for item in fit.calibrations:
        assert item.supported
        assert item.buffer is not None and item.buffer >= 0
        assert item.audit_covered <= item.audit_count
        assert 0.0 <= item.audit_coverage <= 1.0
    # Overall audit metrics only cover supported fixtures (all three here).
    assert fit.audit_count == len(groups["核验"])
    assert 0 <= fit.audit_upper_covered <= fit.audit_count


def test_unsupported_fixture_goes_manual():
    rows = demo_rows()
    groups = _partition(rows)
    # Keep overall cohort sizes above the global floors, but leave 壁挂式 below its own floor.
    cal = [r for r in groups["校准"] if r["fixture"] != "壁挂式"] + [
        r for r in groups["校准"] if r["fixture"] == "壁挂式"][:1]
    audit = [r for r in groups["核验"] if r["fixture"] != "壁挂式"] + [
        r for r in groups["核验"] if r["fixture"] == "壁挂式"][:1]
    assert len(cal) >= 20 and len(audit) >= 15
    fit = DurationFit.train(groups["训练"], cal, audit)
    assert "壁挂式" in fit.unsupported_fixtures
    assert fit.buffers["壁挂式"] is None
    pending = [r for r in groups["待派"]]
    forecasts = fit.forecasts(pending)
    manual = {r["sample_id"]: f for r, f in zip(pending, forecasts) if r["fixture"] == "壁挂式"}
    assert all(f["manual"] and f["reserve"] is None for f in manual.values())
    # Other fixtures still get machine reserves.
    machine = [f for f in forecasts if not f["manual"]]
    assert machine and all(f["reserve"] is not None and f["reserve"] >= 1 for f in machine)


def test_first_run_arranges_all_pending():
    rows = demo_rows()
    result = analyze(rows, 210)
    decisions = {r["sample_id"]: r for r in result["rows"]}
    pending = [r for r in rows if r["cohort"] == "待派"]
    assert len(result["rows"]) == len(pending)
    assert all(r["decision"] == REARRANGED or r["decision"].startswith(CARRIED) or r["decision"] == MANUAL
               for r in result["rows"])
    assert not any(r["decision"] == RETAINED for r in result["rows"])
    arranged = [r for r in result["rows"] if r["decision"] == REARRANGED]
    # Priority order preserved among arranged points.
    prio = {"高": 0, "中": 1, "常规": 2}
    offsets = [int(r["shift_offset"].split("–")[0]) for r in arranged]
    assert offsets == sorted(offsets)
    # Reserves fit within capacity.
    assert sum(r["reserve"] for r in arranged) <= 210
    # Once a point is blocked, every later queue point is also carried.
    carried_seen = False
    for r in result["rows"]:
        if r["decision"].startswith(CARRIED):
            carried_seen = True
        elif carried_seen:
            assert r["decision"] != REARRANGED


def test_gap_helpers():
    occupied = merge_windows([
        {"sample_id": "a", "start": 10, "end": 40},
        {"sample_id": "b", "start": 30, "end": 55},
        {"sample_id": "c", "start": 80, "end": 90},
    ])
    assert occupied == [(10, 55), (80, 90)]
    assert free_gaps(occupied, 120) == [[0, 10], [55, 80], [90, 120]]


def test_retained_windows_are_reused_not_double_counted():
    rows = demo_rows()
    first = analyze(rows, 210)
    # Simulate a signed-off window for the first arranged point.
    arranged = [r for r in first["rows"] if r["decision"] == REARRANGED]
    signed = dict(arranged[0])
    signed["decision"] = RETAINED
    prior = {"rows": [signed]}
    second = analyze(rows, 210, prior_result=prior)
    by_id = {r["sample_id"]: r for r in second["rows"]}
    kept = by_id[signed["sample_id"]]
    assert kept["decision"] == RETAINED
    assert kept["shift_offset"] == signed["shift_offset"]
    assert kept["reserve"] == signed["reserve"]
    # Retained minutes are excluded from the newly used minutes; other points keep priority order
    # and are placed into the remaining continuous gaps.
    assert second["retained_windows"] and second["retained_windows"][0]["sample_id"] == signed["sample_id"]
    new_used = sum(r["reserve"] for r in second["rows"] if r["decision"] == REARRANGED)
    retained_minutes = signed["reserve"]
    assert new_used + retained_minutes <= 210
    # No other point is assigned the same offset as the retained window.
    start, end = (int(x) for x in signed["shift_offset"].replace(" 分", "").split("–"))
    for r in second["rows"]:
        if r["decision"] == REARRANGED:
            s, e = (int(x) for x in r["shift_offset"].replace(" 分", "").split("–"))
            assert e <= start or s >= end


def test_late_completion_recalc_keeps_minutes():
    rows = demo_rows()
    first = analyze(rows, 210)
    target = next(r for r in first["rows"] if r["decision"] == REARRANGED)
    # The signed-off window becomes moot once the late completion record arrives.
    signed = dict(target)
    signed["decision"] = RETAINED
    updated = [dict(r) for r in rows]
    for row in updated:
        if row["sample_id"] == target["sample_id"]:
            row["actual_minutes"] = 37
    second = analyze(updated, 210, prior_result={"rows": [signed]})
    done = next(r for r in second["rows"] if r["sample_id"] == target["sample_id"])
    assert done["decision"] == "完工补齐 · 不占本班"
    assert done["shift_offset"] == "已完工" and done["reserve"] == 37
    # The old signed window must not be retained or occupy any minutes after completion.
    assert all(w["sample_id"] != target["sample_id"] for w in second["retained_windows"])
    assert all(r["sample_id"] != target["sample_id"] or r["decision"] != REARRANGED
               for r in second["rows"])
    # Remaining minutes only account for live rearranged points plus any other retained windows.
    live = [r for r in second["rows"] if r["decision"] == REARRANGED]
    retained = [r for r in second["rows"] if r["decision"] == RETAINED]
    assert sum(r["reserve"] for r in live) + sum(r["reserve"] for r in retained) <= 210


def test_rerun_same_batch_is_idempotent():
    rows = demo_rows()
    first = analyze(rows, 210)
    second = analyze(rows, 210, prior_result={"rows": first["rows"]})
    # Without any retained flag in prior rows, rerun reproduces the same arrangement.
    assert [r["sample_id"] for r in first["rows"]] == [r["sample_id"] for r in second["rows"]]
    assert [(r["decision"], r["shift_offset"], r["reserve"]) for r in first["rows"]] == \
           [(r["decision"], r["shift_offset"], r["reserve"]) for r in second["rows"]]


def test_manual_point_blocks_neither_nor_consumes_minutes():
    rows = demo_rows()
    groups = _partition(rows)
    fit = DurationFit.train(groups["训练"], groups["校准"], groups["核验"])
    pending = sorted(groups["待派"], key=queue_order)
    forecasts = fit.forecasts(pending)
    # Force the highest-priority point to be manual; later points still get scheduled around it.
    forecasts[0]["manual"] = True
    forecasts[0]["reserve"] = None
    decisions, assigned, used = reserve_shift(pending, forecasts, 210)
    assert decisions[0]["decision"] == MANUAL
    assert all(r["reserve"] is not None for r in decisions[1:] if r["decision"] == REARRANGED)
    assert used == sum(r["reserve"] for r in decisions if r["decision"] == REARRANGED)


def test_retained_window_creates_continuous_gaps():
    rows = demo_rows()
    groups = _partition(rows)
    fit = DurationFit.train(groups["训练"], groups["校准"], groups["核验"])
    pending = sorted(groups["待派"], key=queue_order)
    forecasts = fit.forecasts(pending)
    # Pin the first queue point as a retained window in the middle of the shift.
    retained = [{"sample_id": pending[0]["sample_id"], "start": 60, "end": 60 + forecasts[0]["reserve"]}]
    decisions, assigned, used = reserve_shift(pending, forecasts, 210, retained)
    by_id = {d["sample_id"]: d for d in decisions}
    kept = by_id[pending[0]["sample_id"]]
    assert kept["decision"] == RETAINED and kept["shift_offset"] == f"60–{60 + forecasts[0]['reserve']} 分"
    # Every rearranged window avoids the retained interval and stays inside the shift.
    for d in decisions:
        if d["decision"] == REARRANGED:
            s, e = (int(x) for x in d["shift_offset"].replace(" 分", "").split("–"))
            assert 0 <= s < e <= 210
            assert e <= 60 or s >= 60 + forecasts[0]["reserve"]
    # Newly used minutes exclude the retained window length.
    assert used == sum(d["reserve"] for d in decisions if d["decision"] == REARRANGED)
    assert used + (forecasts[0]["reserve"]) <= 210


def test_pending_actual_minutes_validation():
    rows = demo_rows()
    updated = [dict(r) for r in rows]
    for row in updated:
        if row["cohort"] == "待派":
            row["actual_minutes"] = 9999
            break
    try:
        _partition(updated)
    except ValueError as exc:
        assert "实际停用时间" in str(exc)
    else:
        raise AssertionError("out-of-range late completion should be rejected")


def test_retained_over_capacity_rejected():
    rows = demo_rows()
    first = analyze(rows, 210)
    arranged = [r for r in first["rows"] if r["decision"] == REARRANGED]
    signed = [dict(item, decision=RETAINED) for item in arranged]
    try:
        analyze(rows, 30, prior_result={"rows": signed})
    except ValueError as exc:
        assert "已签发停用时段" in str(exc)
    else:
        raise AssertionError("retained windows over capacity should be rejected")


def test_retained_then_rearranged_marking():
    rows = demo_rows()
    first = analyze(rows, 720)
    arranged = [r for r in first["rows"] if r["decision"] == REARRANGED]
    assert len(arranged) >= 3
    signed = [dict(item, decision=RETAINED) for item in arranged[:2]]
    second = analyze(rows, 720, prior_result={"rows": signed})
    labels = {r["sample_id"]: r["decision"] for r in second["rows"]}
    for item in signed:
        assert labels[item["sample_id"]] == RETAINED
    assert any(r["decision"] == REARRANGED for r in second["rows"])
    assert all(r["decision"] in (RETAINED, REARRANGED) or r["decision"].startswith(CARRIED)
               for r in second["rows"])


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("all tests passed")
