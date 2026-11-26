"""Estimate center durations and independently verify per-fixture upper durations.

完工工单按饮水点整组划入训练、校准或核验：同一饮水点的历史记录只出现在一组中，
避免同点样本跨组造成的信息泄漏。90% 工时上界按机型分别校准，样本不足以支撑
上界的机型不给出机器估计，留给人工估时。
"""

from dataclasses import dataclass
from math import ceil

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .work_order import ACCESS_TYPES, FIXTURES, HARDNESS_BANDS


COVERAGE = 0.90
# 各机型在训练、校准、核验三组中至少需要的完工工单数；不足则该机型改由人工估时。
# 校准门槛取 10：ceil((10+1)×0.90)=10，恰好允许取到该机型最大残差作为保守上界。
MIN_TRAIN_PER_FIXTURE = 12
MIN_CALIBRATION_PER_FIXTURE = 10
MIN_AUDIT_PER_FIXTURE = 5


def _expert_features(row: dict) -> list:
    # Encode fixture as flags to avoid imposing an ordering between machine designs.
    fixture_flags = [int(row["fixture"] == fixture) for fixture in FIXTURES]
    return fixture_flags + [
        row["outlets"],
        row["idle_days"],
        HARDNESS_BANDS.index(row["hardness_band"]),
        row["scale_grade"],
        ACCESS_TYPES.index(row["access"]),
    ]


def _inputs(rows: list[dict]) -> np.ndarray:
    return np.asarray([_expert_features(row) for row in rows], dtype=float)


def _minutes(rows: list[dict]) -> np.ndarray:
    return np.asarray([row["actual_minutes"] for row in rows], dtype=float)


def validate_site_groups(history: list[dict], calibration: list[dict], audit: list[dict]) -> None:
    """核验三组数据确实按饮水点整组划分，同一饮水点不得跨组出现。"""
    seen: dict[str, str] = {}
    for cohort_name, cohort in (("训练", history), ("校准", calibration), ("核验", audit)):
        for row in cohort:
            site = row["site"]
            if site in seen and seen[site] != cohort_name:
                raise ValueError(
                    f"饮水点「{site}」同时出现在{seen[site]}与{cohort_name}组。"
                    "训练、校准和核验需按饮水点整组划分。"
                )
            seen[site] = cohort_name


def _counts(rows: list[dict]) -> dict[str, int]:
    counts = {fixture: 0 for fixture in FIXTURES}
    for row in rows:
        counts[row["fixture"]] += 1
    return counts


@dataclass(frozen=True)
class FixtureCalibration:
    fixture: str
    supported: bool
    buffer: float | None
    calibration_size: int
    audit_count: int
    audit_covered: int
    audit_coverage: float | None
    reason: str = ""


@dataclass(frozen=True)
class DurationFit:
    model: HistGradientBoostingRegressor
    buffers: dict[str, float | None]
    calibrations: tuple[FixtureCalibration, ...]
    unsupported_fixtures: frozenset[str]
    audit_mae: float | None
    audit_upper_covered: int
    audit_count: int
    audit_coverage: float

    @classmethod
    def train(cls, history: list[dict], calibration: list[dict], audit: list[dict]) -> "DurationFit":
        if len(history) < 40 or len(calibration) < 20 or len(audit) < 15:
            raise ValueError("请准备至少 40 条训练、20 条校准及 15 条独立核验工单。")
        if len({row["actual_minutes"] for row in history}) < 2:
            raise ValueError("训练工单的实际停用时长相同，无法拟合工时差异。")
        validate_site_groups(history, calibration, audit)

        train_counts = _counts(history)
        cal_counts = _counts(calibration)
        audit_counts = _counts(audit)

        estimator = HistGradientBoostingRegressor(
            learning_rate=0.10,
            max_iter=120,
            max_leaf_nodes=12,
            min_samples_leaf=10,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=112506,
        )
        estimator.fit(_inputs(history), _minutes(history))

        calibration_center = cls.predict(estimator, calibration)
        calibration_actual = _minutes(calibration)
        audit_center = cls.predict(estimator, audit)
        audit_actual = _minutes(audit)

        buffers: dict[str, float | None] = {}
        calibrations: list[FixtureCalibration] = []
        unsupported: set[str] = set()
        for fixture in FIXTURES:
            cal_idx = [i for i, row in enumerate(calibration) if row["fixture"] == fixture]
            audit_idx = [i for i, row in enumerate(audit) if row["fixture"] == fixture]
            enough = (
                train_counts[fixture] >= MIN_TRAIN_PER_FIXTURE
                and cal_counts[fixture] >= MIN_CALIBRATION_PER_FIXTURE
                and audit_counts[fixture] >= MIN_AUDIT_PER_FIXTURE
            )
            if not enough:
                buffers[fixture] = None
                unsupported.add(fixture)
                calibrations.append(
                    FixtureCalibration(
                        fixture=fixture,
                        supported=False,
                        buffer=None,
                        calibration_size=cal_counts[fixture],
                        audit_count=audit_counts[fixture],
                        audit_covered=0,
                        audit_coverage=None,
                        reason=(
                            f"样本不足（训练 {train_counts[fixture]}/{MIN_TRAIN_PER_FIXTURE}、"
                            f"校准 {cal_counts[fixture]}/{MIN_CALIBRATION_PER_FIXTURE}、"
                            f"核验 {audit_counts[fixture]}/{MIN_AUDIT_PER_FIXTURE}），留待人工估时。"
                        ),
                    )
                )
                continue

            # 按机型分别取校准残差的 90% 分位作为该机型的非负缓冲。
            residuals = np.sort(calibration_actual[cal_idx] - calibration_center[cal_idx])
            rank = ceil((len(cal_idx) + 1) * COVERAGE)
            buffer = max(0.0, float(residuals[rank - 1]))
            buffers[fixture] = buffer

            upper = np.ceil(audit_center[audit_idx] + buffer)
            covered = int((audit_actual[audit_idx] <= upper).sum())
            count = len(audit_idx)
            calibrations.append(
                FixtureCalibration(
                    fixture=fixture,
                    supported=True,
                    buffer=buffer,
                    calibration_size=cal_counts[fixture],
                    audit_count=count,
                    audit_covered=covered,
                    audit_coverage=covered / count,
                )
            )

        # 总体核验口径只统计机器可支撑的机型；人工估时机型不计入覆盖结论。
        supported_audit_idx = [i for i, row in enumerate(audit) if row["fixture"] not in unsupported]
        if supported_audit_idx:
            supported_actual = audit_actual[supported_audit_idx]
            supported_center = audit_center[supported_audit_idx]
            supported_upper = np.asarray(
                [ceil(center + buffers[audit[i]["fixture"]]) for i, center in zip(supported_audit_idx, supported_center)]
            )
            covered = int((supported_actual <= supported_upper).sum())
            mae = float(np.abs(supported_actual - supported_center).mean())
            coverage = covered / len(supported_audit_idx)
        else:
            covered, mae, coverage = 0, None, 0.0

        return cls(
            model=estimator,
            buffers=buffers,
            calibrations=tuple(calibrations),
            unsupported_fixtures=frozenset(unsupported),
            audit_mae=mae,
            audit_upper_covered=covered,
            audit_count=len(supported_audit_idx),
            audit_coverage=coverage,
        )

    @staticmethod
    def predict(estimator: HistGradientBoostingRegressor, rows: list[dict]) -> np.ndarray:
        return np.maximum(1, estimator.predict(_inputs(rows)))

    def forecasts(self, rows: list[dict]) -> list[dict]:
        estimates = self.predict(self.model, rows)
        output = []
        for row, estimate in zip(rows, estimates):
            center = round(float(estimate), 1)
            fixture = row["fixture"]
            buffer = self.buffers[fixture]
            if buffer is None:
                output.append(
                    {
                        "estimate": center,
                        "reserve": None,
                        "manual": True,
                        "fixture": fixture,
                        "buffer": None,
                    }
                )
            else:
                output.append(
                    {
                        "estimate": center,
                        "reserve": ceil(float(estimate) + buffer),
                        "manual": False,
                        "fixture": fixture,
                        "buffer": round(buffer, 1),
                    }
                )
        return output
