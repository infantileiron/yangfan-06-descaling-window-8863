import { api } from '../api/workspace.js';
import { resultChart } from '../components/chart.js';
import { empty, exportButton, heading } from '../components/common/heading.js';
import { status } from '../components/common/status.js';
import { table } from '../components/common/table.js';
import { escapeHtml as e, shortId, timeText } from '../utils/format.js';

const DECISION_CLASS = {
  '沿用已签发': 'retained',
  '改排': 'rearranged',
  '人工估时': 'manual',
};

function decisionCell(value) {
  const key = Object.keys(DECISION_CLASS).find(prefix => value.startsWith(prefix));
  const cls = key ? `decision s-${DECISION_CLASS[key]}` : 'decision';
  return `<span class="${cls}">${e(value)}</span>`;
}

function fixtureCalibrationPanel(result) {
  const items = result.fixture_calibration || [];
  if (!items.length) return '';
  const rows = items.map(item => item.supported ? {
    fixture: item.fixture,
    buffer: item.buffer,
    calibration_size: item.calibration_size,
    coverage: `${item.audit_covered}/${item.audit_count}`,
    status: '可机器预留',
    reason: '—',
  } : {
    fixture: item.fixture,
    buffer: null,
    calibration_size: item.calibration_size,
    coverage: `${item.audit_covered}/${item.audit_count}`,
    status: '人工估时',
    reason: item.reason,
  });
  const columns = [
    { key: 'fixture', label: '设备构型' },
    { key: 'status', label: '上界口径' },
    { key: 'buffer', label: '校准缓冲（分）' },
    { key: 'calibration_size', label: '校准样本' },
    { key: 'coverage', label: '核验覆盖' },
    { key: 'reason', label: '说明' },
  ];
  return `<h3>按机型 90% 工时上界</h3>${table(columns, rows, (row, column, value) => {
    if (column.key === 'status') {
      return row.status === '人工估时'
        ? '<span class="decision s-manual">人工估时</span>'
        : '<span class="decision s-rearranged">可机器预留</span>';
    }
    return e(value);
  })}`;
}

export async function resultsPage(profile, account, id) {
  const runs = await api.runs();
  const chosen = id || runs[0]?.id;
  if (!chosen) return { html: heading(profile.labels.results, profile.algorithm) +
    empty('还没有计算结果', '创建计算单，等待后台完成计算。', '<a href="#runs">回计算页面</a>') };
  const run = await api.run(chosen);
  const selector = runs.map(item => `<option value="${item.id}" ${item.id === run.id ? 'selected' : ''}>
      ${e(item.label)} · ${e(shortId(item.id))}</option>`).join('');
  const actions = run.result ? exportButton('/runs/' + run.id + '/csv', 'analysis.csv', '导出计算结果') : '';
  const intro = heading(profile.labels.results, profile.labels.action, actions) +
    `<div class="result-pick"><label>计算单<select id="choose-result">${selector}</select></label>
    ${status(run.status)}<span class="muted">${e(timeText(run.created_at))}</span></div>`;
  const mount = root => {
    root.querySelector('#choose-result').onchange = event => { location.hash = '#results/' + event.target.value; };
  };
  if (!run.result) {
    return {
      html: intro + (run.status === 'failed' ?
        empty('计算失败', run.error, '<a href="#runs">调整输入后重试</a>') :
        `<div class="empty"><h2>等待后台计算</h2><p>页面会自动更新当前计算状态。</p></div>`),
      mount,
      poll: ['queued', 'running'].includes(run.status),
    };
  }
  const result = run.result;
  const manualHint = result.manual_points?.length
    ? `<p class="muted">以下点位样本撑不起机型上界，未占用机器预留，留待人工估时：
       ${result.manual_points.map(item => `<strong>${e(item)}</strong>`).join('、')}</p>` : '';
  return {
    html: intro + `<div class="board results-board"><aside class="side">
      <h2>本次口径</h2><dl class="meta"><dt>${e(profile.parameter.label)}</dt><dd>${e(run.parameter)}</dd>
      <dt>数据版本</dt><dd><a href="#datasets/${run.dataset_id}">${shortId(run.dataset_id)}</a></dd>
      </dl><p class="muted">${e(profile.downstream)}</p>
      <a class="button" href="#handoff/${run.id}">查看签审</a>
      </aside><section class="work">
      <h2>${e(result.summary)}</h2>
      <dl class="metrics">${result.metrics.map(metric => `<div><dt>${e(metric.label)}</dt><dd>${e(metric.value)}</dd></div>`).join('')}</dl>
      ${manualHint}
      ${resultChart(result.rows, profile.chart)}
      ${fixtureCalibrationPanel(result)}
      <h3>${e(profile.labels.action)}</h3>
      ${table(profile.result_columns, result.rows, (row, column, value) =>
        column.key === 'decision' ? decisionCell(value) : e(value))}
      <details class="details"><summary>计算说明</summary><ul>${result.notes.map(note => '<li>' + e(note) + '</li>').join('')}</ul></details>
      </section></div>`,
    mount,
  };
}
