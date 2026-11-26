import json
import logging
import math
from datetime import timedelta

from sqlalchemy import and_, or_, select, update

from src.business.algorithm import analyze
from src.business.profile import PROFILE
from src.config.settings import ARTIFACTS, Session
from src.constants.workflow import Decision, Stage
from src.models.base import new_id, utcnow
from src.models.dataset import Dataset
from src.models.review import Review
from src.models.run import Run
from src.services.audit import record
from src.services.exports import result_keys
from src.utils.csv_data import render_csv

log = logging.getLogger(__name__)
LEASE = timedelta(minutes=10)
MAX_ATTEMPTS = 3


def claim():
    expired = utcnow() - LEASE
    stale = and_(Run.status == Stage.RUNNING.value, Run.started_at < expired)
    available = or_(Run.status == Stage.QUEUED.value, stale)
    with Session.begin() as db:
        exhausted = db.scalars(select(Run).where(stale, Run.attempts >= MAX_ATTEMPTS).with_for_update(skip_locked=True))
        for run in exhausted:
            run.status = Stage.FAILED.value
            run.error = "后台任务多次中断。请提交新的计算单。"
            run.finished_at = utcnow()
            record(db, "worker", "run_failed", run.id)
        run = db.scalar(
            select(Run).where(available, Run.attempts < MAX_ATTEMPTS)
            .order_by(Run.created_at, Run.id).limit(1).with_for_update(skip_locked=True)
        )
        if run is None:
            return None
        run.status = Stage.RUNNING.value
        run.lease = new_id()
        run.started_at = utcnow()
        run.attempts += 1
        dataset = db.get(Dataset, run.dataset_id)
        return run.id, run.lease, run.parameter, dataset.rows


def verify_result(result):
    if not result["rows"]:
        raise ValueError("当前参数没有得到可交接的结果。请检查数据并调整参数。")
    samples = set()
    chart = PROFILE["chart"]["key"]
    for row in result["rows"]:
        if not set(result_keys()).issubset(row) or row["sample_id"] in samples:
            raise ValueError("算法结果包含重复样本或缺少导出列。")
        # 人工估时点位没有机器预留上界，允许图表字段为空。
        value = row[chart]
        if value is not None and (not isinstance(value, (float, int)) or not math.isfinite(value)):
            raise ValueError("算法结果包含无效的图表数值。")
        samples.add(row["sample_id"])
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


def _latest_succeeded_result(run_id: str) -> dict | None:
    """取同数据版本最近一次已签发计算单的结果。

    只有经复核员签发（approve）并勾选的样本才算已签发停用时段；返回结果中这些行
    带 retained 标记，analyze 会原样沿用其窗口，重算本班时不重复占用分钟。
    """
    with Session() as db:
        current = db.get(Run, run_id)
        if current is None:
            return None
        approved = db.scalar(
            select(Run)
            .join(Review, Review.run_id == Run.id)
            .where(
                Run.dataset_id == current.dataset_id,
                Run.status == Stage.SUCCEEDED.value,
                Run.id != run_id,
                Review.decision == Decision.APPROVE.value,
            )
            .order_by(Review.created_at.desc(), Run.finished_at.desc(), Run.id.desc())
            .limit(1)
        )
        if approved is None or not approved.result:
            return None
        review = db.scalar(select(Review).where(Review.run_id == approved.id))
        signed = set(review.samples if review else [])
        result = json.loads(json.dumps(approved.result, ensure_ascii=False))
        for row in result.get("rows", []):
            row["retained"] = row["sample_id"] in signed
        return result


def execute(job):
    run_id, lease, parameter, rows = job
    artifact = None
    result = None
    error = None
    try:
        # 重算本班时带入同一数据版本上一次成功结果，已签发停用时段照旧保留、
        # 不重复占用分钟；首次计算或无成功历史时 prior_result 为空。
        prior_result = _latest_succeeded_result(run_id)
        result = verify_result(analyze(rows, parameter, prior_result=prior_result))
        artifact = f"{run_id}-{lease}.csv"
        path = ARTIFACTS / artifact
        temporary = path.with_suffix(".tmp")
        temporary.write_text("\ufeff" + render_csv(result["rows"], result_keys(), protect=True), encoding="utf-8")
        temporary.replace(path)
    except ValueError as exc:
        error = str(exc)
    except Exception:
        log.exception("Run %s failed", run_id)
        error = "计算或导出失败。请检查输入并重新提交。"
    if error:
        result = None
    stage = Stage.FAILED.value if error else Stage.SUCCEEDED.value
    with Session.begin() as db:
        change = db.execute(update(Run).where(Run.id == run_id, Run.lease == lease, Run.status == Stage.RUNNING.value).values(
            status=stage, result=result, artifact=artifact if not error else None, error=error, finished_at=utcnow(),
        ))
        if change.rowcount:
            record(db, "worker", f"run_{stage}", run_id)
    if artifact and (error or not change.rowcount):
        (ARTIFACTS / artifact).unlink(missing_ok=True)
