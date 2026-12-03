#用于展示准确率，精确率，召回率，f1分数，假阳性率等指标，画出ROC 曲线、AUC，PR 曲线与 AUPR
#使用8088端口再网页端输出，具体实现再该代码中实现，最后接入主函数中启动
#每一个指标都要有相应的说明

"""模型识别能力评估展示（Ability Map）。

在 8088 端口启动一个网页，展示模型识别能力的各项指标：
    准确率、精确率、召回率、F1 分数、假阳性率、特异度。

每个指标都配有中文说明，便于理解。

========================================================================
⚠️ 数据来源说明（重要，务必先读）
========================================================================
本模块只做「计算」与「展示」，绝不「编造」数据。

所有指标都依赖混淆矩阵的四个量 TP / TN / FP / FN，它们必须来自：
  1. 人工标注的金标（ground truth）：由人（医生 / 开发者）为一批病例
     标注「正确答案」。例如：每个病例"该去哪个专科"。
  2. 模型预测（prediction）：系统对同一批病例的实际输出。

将「金标」与「模型预测」逐条对比，才能统计出 TP/TN/FP/FN。
—— 这一步「人工打标签」无法由代码自动完成，需要人为标注。

关于 ROC/AUC、PR/AUPR（已实现，基于「排名代理分数」）：
  这两类曲线需要「模型输出的概率分数」（如"是皮肤科的概率 0.8"）。
  当前模型 API 只返回分类标签，但路由结果 specialties 是**有序**的
  （第 1 名是模型最怀疑的专科），因此用「排名代理分数」代替真实概率：
      路由第 1 名 = 1.0，第 2 名 = 0.5，第 3 名 = 0.25，未入选 = 0.0
  这是**从模型输出的排序推导的确定性分数，不是编造数据**。它刻画的是
  「模型把正确专科排得靠不靠前」，与真实概率有差距；将来模型 API 支持
  logprobs 后，替换 compute_roc_auc / compute_pr_auc 的输入即可。
========================================================================
"""

from __future__ import annotations

from typing import Any, Sequence

from app.modle_recognition.accuracy import accuracy
from app.modle_recognition.precision import precision
from app.modle_recognition.recall import recall
from app.modle_recognition.f1_score import f1_score
from app.modle_recognition.FPR import fpr


# ---------------------------------------------------------------------------
# 1. 混淆矩阵
# ---------------------------------------------------------------------------
def confusion_matrix(
    y_true: Sequence, y_pred: Sequence, positive=1
) -> tuple[int, int, int, int]:
    """根据「真实标签（金标）」和「模型预测标签」逐条对比，统计混淆矩阵。

    Args:
        y_true: 真实标签（金标，人工标注）列表。
        y_pred: 模型预测标签列表，长度须与 y_true 一致。
        positive: 表示「正类」的取值，默认 1（正类是什么由具体任务决定）。

    Returns:
        (tp, tn, fp, fn) 四个整数。

    Raises:
        ValueError: y_true 与 y_pred 长度不一致时。
    """
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true 与 y_pred 长度不一致：{len(y_true)} != {len(y_pred)}"
        )

    tp = tn = fp = fn = 0
    for true, pred in zip(y_true, y_pred):
        if true == positive and pred == positive:
            tp += 1
        elif true == positive and pred != positive:
            fn += 1
        elif true != positive and pred == positive:
            fp += 1
        else:
            tn += 1
    return tp, tn, fp, fn


# ---------------------------------------------------------------------------
# 2. 指标汇总
# ---------------------------------------------------------------------------
def compute_metrics(tp: int, tn: int, fp: int, fn: int) -> dict[str, float]:
    """汇总全部评估指标（不依赖概率，可直接由混淆矩阵得到）。

    返回：accuracy / precision / recall / f1_score / fpr / specificity。
    """
    acc = accuracy(tp, tn, fp, fn)
    pre = precision(tp, fp)
    rec = recall(tp, fn)
    f1 = f1_score(pre, rec)
    fpr_val = fpr(fp, tn)
    spec = 1.0 - fpr_val
    return {
        "accuracy": acc,
        "precision": pre,
        "recall": rec,
        "f1_score": f1,
        "fpr": fpr_val,
        "specificity": spec,
    }


# ---------------------------------------------------------------------------
# 3. 每个指标的说明（网页上展示）
# ---------------------------------------------------------------------------
METRIC_DESCRIPTIONS: dict[str, str] = {
    "accuracy": "准确率：所有预测中判断正确的比例 = (TP+TN)/总数。类别均衡时有效。",
    "precision": "精确率：预测为「正」的样本里真正是「正」的比例 = TP/(TP+FP)。衡量「报得准不准」，误报代价高时重要。",
    "recall": "召回率：实际为「正」的样本里被正确找出的比例 = TP/(TP+FN)。衡量「查得全不全」，漏报代价高时（如医疗）最重要。",
    "f1_score": "F1 分数：精确率与召回率的调和平均 = 2·P·R/(P+R)。两者都高时 F1 才高，类别不平衡时比准确率可靠。",
    "fpr": "假阳性率：实际为「负」的样本里被误判为「正」的比例 = FP/(FP+TN)。越低越好（理想为 0）。",
    "specificity": "特异度：实际为「负」的样本里被正确判为「负」的比例 = TN/(TN+FP) = 1-FPR。越高越好。",
}


# ---------------------------------------------------------------------------
# 4. ROC/AUC、PR/AUPR（基于排名代理分数的真实实现）
# ---------------------------------------------------------------------------
def compute_roc_auc(y_true: Sequence, y_score: Sequence) -> dict[str, Any] | None:
    """计算 ROC 曲线数据与 AUC 值。

    Args:
        y_true: 真实标签（1=正类，0=负类）。多分类场景由调用方按
            「一个样本 x 一个候选类」展开成 0/1 序列（one-vs-rest）。
        y_score: 每个样本的分数（代理分数或真实概率，0~1）。

    Returns:
        {"curve": {"fpr": [...], "tpr": [...]}, "auc": float}；
        正类或负类数量为 0 时返回 None（ROC 无从谈起）。

    算法：分数降序逐阈值累积 TP/FP → 一系列 (FPR, TPR) 点 → 梯形法求
    曲线下面积。手写实现是为了不加 sklearn 依赖，逻辑只有几十行且可验证。
    """
    pairs = [(1 if t == 1 else 0, float(s)) for t, s in zip(y_true, y_score)]
    total_pos = sum(t for t, _ in pairs)
    total_neg = len(pairs) - total_pos
    if total_pos == 0 or total_neg == 0:
        return None

    pairs.sort(key=lambda p: p[1], reverse=True)
    fpr: list[float] = [0.0]
    tpr: list[float] = [0.0]
    tp = fp = 0
    i, n = 0, len(pairs)
    while i < n:
        score = pairs[i][1]
        # 同分的一起处理（阈值相同，曲线点只落一个）
        while i < n and pairs[i][1] == score:
            if pairs[i][0] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        fpr.append(fp / total_neg)
        tpr.append(tp / total_pos)

    auc = sum(
        (fpr[j] - fpr[j - 1]) * (tpr[j] + tpr[j - 1]) / 2.0
        for j in range(1, len(fpr))
    )
    return {"curve": {"fpr": fpr, "tpr": tpr}, "auc": round(auc, 4)}


def compute_pr_auc(y_true: Sequence, y_score: Sequence) -> dict[str, Any] | None:
    """计算 PR 曲线数据与 AUPR 值。

    Args 与返回结构同 `compute_roc_auc`（curve 键为 recall/precision，
    面积键为 aupr）。正类为 0 时返回 None。

    PR 曲线从 (0, 1) 出发（一个都没报时不会报错），随阈值降低遍历。
    """
    pairs = [(1 if t == 1 else 0, float(s)) for t, s in zip(y_true, y_score)]
    total_pos = sum(t for t, _ in pairs)
    if total_pos == 0:
        return None

    pairs.sort(key=lambda p: p[1], reverse=True)
    recall: list[float] = [0.0]
    precision: list[float] = [1.0]
    tp = fp = 0
    i, n = 0, len(pairs)
    while i < n:
        score = pairs[i][1]
        while i < n and pairs[i][1] == score:
            if pairs[i][0] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        recall.append(tp / total_pos)
        precision.append(tp / (tp + fp))

    aupr = sum(
        (recall[j] - recall[j - 1]) * (precision[j] + precision[j - 1]) / 2.0
        for j in range(1, len(recall))
    )
    return {"curve": {"recall": recall, "precision": precision}, "aupr": round(aupr, 4)}


# ---------------------------------------------------------------------------
# 5. 评估入口
# ---------------------------------------------------------------------------
def evaluate(
    y_true: Sequence, y_pred: Sequence, positive=1
) -> dict[str, Any]:
    """评估入口：传入「金标」和「模型预测」两个列表，返回完整结果。

    Args:
        y_true: 真实标签（金标，人工标注）。
        y_pred: 模型预测标签。
        positive: 正类的取值，默认 1。

    Returns:
        dict，结构：
        {
            "confusion_matrix": {"tp": .., "tn": .., "fp": .., "fn": ..,
                                 "total": ..},
            "metrics": { 六项指标 },
            "descriptions": { 每个指标的说明 },
            "roc_auc": None,   # 待概率数据接入
            "pr_auc": None,    # 待概率数据接入
        }
    """
    tp, tn, fp, fn = confusion_matrix(y_true, y_pred, positive=positive)
    metrics = compute_metrics(tp, tn, fp, fn)
    return {
        "confusion_matrix": {
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "total": tp + tn + fp + fn,
        },
        "metrics": metrics,
        "descriptions": METRIC_DESCRIPTIONS,
        "roc_auc": None,  # evaluate 只有标签没有分数；由 contact.py 算好填入
        "pr_auc": None,   # 同上
    }


# ---------------------------------------------------------------------------
# 6. 网页服务（8088 端口，前端 JS / ECharts 画图）
# ---------------------------------------------------------------------------
# 保存最近一次评估结果，供网页读取（数据格式未定，先用最灵活的"两个列表"）。
_current_result: dict[str, Any] | None = None


def set_result(result: dict[str, Any]) -> None:
    """把评估结果写入模块级变量，供网页服务读取。"""
    global _current_result
    _current_result = result


def _build_html() -> str:
    """返回网页 HTML（内嵌 ECharts，前端 JS 负责画图）。

    展示「模型能力 + RAG 检索能力」的量化对比：
      1. 模型 + RAG 三路核心指标（无RAG / 向量RAG / 混合RAG）对比表；
      2. 每类 Recall、每类 F1 的三路分组柱状图；
      3. 纯检索通道（vector vs hybrid，无模型）命中率对比；
      4. 三路混淆矩阵。
    数据来自 data/evaluation/lcmdc/rag_model_compare_result.json。
    """
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>模型识别能力 · RAG 对比评估</title>
<!-- ECharts 多源同步回退。该 script 在 <head> 内同步阻塞，源太慢会直接白屏。
     本机实测同一文件（约 1.0MB）：cdn.bootcdn.net ≈122KB/s / 8.4s，unpkg ≈144KB/s / 7.2s，
     而原 cdn.jsdelivr.net 仅 ≈21.5KB/s / 48.1s —— 故主源改镜像，原源保留为最后回退。 -->
<script src="https://cdn.bootcdn.net/ajax/libs/echarts/5.5.0/echarts.min.js"></script>
<script>window.echarts||document.write('<script src="https://unpkg.com/echarts@5/dist/echarts.min.js"><\\/script>');</script>
<script>window.echarts||document.write('<script src="https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js"><\\/script>');</script>
<style>
  :root { --bg:#f7f8fa; --card:#ffffff; --line:#eef0f3; --text:#1f2329;
          --muted:#8a919f; --sub:#5f6570; --blue:#3370ff; --green:#1d9e75;
          --orange:#f08c00; }
  * { box-sizing: border-box; }
  body { font-family: -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
         margin: 0; padding: 24px; background: var(--bg); color: var(--text); }
  h1 { font-size: 20px; font-weight: 600; margin: 0 0 4px; }
  .sub { color: var(--muted); font-size: 13px; margin-bottom: 20px; line-height: 1.6; }
  .section { margin-bottom: 20px; }
  .section-title { font-size: 15px; font-weight: 600; margin: 0 0 12px;
                   padding-left: 9px; border-left: 3px solid var(--blue); }
  .cards { display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 14px; }
  .card { flex: 1 1 150px; background: var(--card); border-radius: 10px;
          padding: 14px 16px; box-shadow: 0 1px 3px rgba(0,0,0,.06); }
  .card .name { font-size: 13px; color: var(--sub); }
  .card .value { font-size: 26px; font-weight: 600; margin: 6px 0; }
  .card .tag { font-size: 11px; color: var(--muted); }
  .chart { background: var(--card); border-radius: 10px; padding: 16px;
           box-shadow: 0 1px 3px rgba(0,0,0,.06); margin-bottom: 16px; }
  .empty { text-align: center; padding: 70px 0; color: var(--muted); font-size: 15px; }
  table.cmp { width: 100%; border-collapse: collapse; font-size: 13px; }
  table.cmp th, table.cmp td { text-align: center; padding: 9px 10px;
           border-bottom: 1px solid var(--line); }
  table.cmp th { color: var(--sub); font-weight: 500; background: #fafbfc; }
  table.cmp td { color: var(--text); }
  table.cmp td.rowhead, table.cmp th.rowhead { text-align: left; font-weight: 500; }
  table.cmp tr:last-child td { border-bottom: none; }
  .best { color: var(--green); font-weight: 600; }
  .conf-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; }
  .conf-table { width: 100%; border-collapse: collapse; font-size: 12px; }
  .conf-table th, .conf-table td { padding: 6px 8px; text-align: center;
           border: 1px solid var(--line); }
  .conf-table th { background: #fafbfc; color: var(--sub); font-weight: 500; }
  .conf-table td.diag { background: #eef4ff; font-weight: 600; }
  .conf-table td.rowhead, .conf-table th.rowhead { text-align: left; }
  .note { font-size: 12px; color: var(--muted); line-height: 1.7; margin-top: 6px; }
</style>
</head>
<body>
<h1>模型识别能力 · RAG 对比评估</h1>
<div class="sub" id="sub">数据加载中…</div>
<div id="app"><div class="empty">尚未评估 —— 请先运行评测脚本生成对比结果</div></div>
<script>
const MODES = ['off', 'vector', 'hybrid'];
const MODE_NAME = { off: '无RAG', vector: '向量RAG', hybrid: '混合RAG' };
const MODE_FULL = { off: '无RAG(纯模型)', vector: '向量检索RAG', hybrid: '混合检索RAG' };
const MODE_COLOR = { off: '#8a919f', vector: '#3370ff', hybrid: '#1d9e75' };

function pct(v) { return v == null ? '-' : (v * 100).toFixed(2) + '%'; }
function sec(v) { return v == null ? '-' : v.toFixed(2) + 's'; }
function esc(s) { return String(s == null ? '' : s).replace(/[&<>"]/g,
  c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }

async function load() {
  const resp = await fetch('/api/metrics');
  if (resp.status !== 200) return;
  const data = await resp.json();
  const app = document.getElementById('app');
  const subEl = document.getElementById('sub');

  const kind = data.evaluation_kind;
  const mc = data.model_compare || {};
  const rc = data.retrieval_compare || {};
  const ds = data.dataset || {};
  // 被测模型元信息（来自评测脚本写入的 gateway 实际解析值；缺失时回落为旧文案）
  const mm = data.model || {};
  const modelLabel = mm.name
    ? ('被测模型：' + esc(mm.name) + (mm.base_url ? '（' + esc(mm.base_url) + '）' : ''))
    : '被测模型：未标注（旧版结果文件）';

  const hasModel = kind === 'rag_model_compare' &&
    ['off','vector','hybrid'].every(m => mc[m]);
  const hasRetrieval = !!(rc.vector && rc.hybrid);

  if (!hasModel && !hasRetrieval) {
    app.innerHTML = '<div class="empty">尚未评估 —— 请先运行 scripts/eval_model_rag_compare.py 与 scripts/eval_rag_channels.py，再运行 scripts/build_rag_compare_result.py 生成结果</div>';
    subEl.textContent = '数据来源：data/evaluation/lcmdc/rag_model_compare_result.json';
    return;
  }

  const sp = (ds.specialties && ds.specialties.length)
    ? ds.specialties : ['眼科', '耳鼻喉科', '骨科', '皮肤科'];
  subEl.innerHTML = '数据集：' + esc(ds.name || 'LCMDC 四专科分诊评测集') +
    '（官方 test 子集 ' + (ds.total_samples || 14174) + ' 条；' +
    (hasModel ? '模型三路对比每路 ' + (ds.model_per_mode_n || mc.off.total || 200) + ' 条；' : '') +
    (hasRetrieval ? '纯检索对比 ' + rc.n + ' 条）' : '）') +
    '<br>' + modelLabel;

  let html = '';

  // ---------- 1. 模型 + RAG 三路核心指标 ----------
  if (hasModel) {
    const accs = MODES.map(m => mc[m].accuracy);
    const bestAcc = Math.max.apply(null, accs);
    html += '<div class="section"><div class="section-title">模型能力 + RAG 增益（三路对比）</div>';
    html += '<div class="cards">' + MODES.map(m =>
      '<div class="card"><div class="name">' + MODE_FULL[m] +
      '</div><div class="value" style="color:' + MODE_COLOR[m] + '">' + pct(mc[m].accuracy) +
      '</div><div class="tag">' + (mc[m].accuracy === bestAcc ? '准确率最高' : '空预测 ' + mc[m].empty_count + ' 条') +
      '</div></div>').join('') + '</div>';

    html += '<div class="section"><div class="section-title">纯模型能力（无 RAG）三大核心指标</div>';
    html += '<div class="cards">' +
      '<div class="card"><div class="name">准确率 Accuracy</div><div class="value" style="color:#8a919f">' + pct(mc.off.accuracy) +
      '</div><div class="tag">(TP+TN) / 总数，类别均衡时有效</div></div>' +
      '<div class="card"><div class="name">精确率 Precision</div><div class="value" style="color:#8a919f">' + pct(mc.off.macro_p) +
      '</div><div class="tag">Macro 宏平均 = 报得准不准</div></div>' +
      '<div class="card"><div class="name">召回率 Recall</div><div class="value" style="color:#8a919f">' + pct(mc.off.macro_r) +
      '</div><div class="tag">Macro 宏平均 = 查得全不全</div></div>' +
      '</div></div>';

    const rows = [
      ['accuracy', '准确率', pct],
      ['macro_f1', 'Macro-F1', pct],
      ['macro_p', 'Macro-P', pct],
      ['macro_r', 'Macro-R', pct],
      ['empty_rate', '空预测率', pct],
      ['avg_time', '均耗时', sec],
    ];
    html += '<div class="chart"><table class="cmp"><thead><tr><th class="rowhead">指标</th>' +
      MODES.map(m => '<th>' + MODE_FULL[m] + '</th>').join('') + '</tr></thead><tbody>';
    for (const [key, label, fmt] of rows) {
      const vals = MODES.map(m => mc[m][key]);
      let bestIdx = -1;
      if (key === 'empty_rate' || key === 'avg_time') {
        // 越低越好
        const nums = vals.map(v => v == null ? Infinity : v);
        bestIdx = nums.indexOf(Math.min.apply(null, nums));
      } else {
        const nums = vals.map(v => v == null ? -Infinity : v);
        bestIdx = nums.indexOf(Math.max.apply(null, nums));
      }
      html += '<tr><td class="rowhead">' + label + '</td>' + MODES.map((m, i) =>
        '<td' + (i === bestIdx ? ' class="best"' : '') + '>' + fmt(mc[m][key]) + '</td>'
      ).join('') + '</tr>';
    }
    html += '</tbody></table></div>';

    html += '<div class="chart" id="recallChart" style="height:320px"></div>';
    html += '<div class="chart" id="f1Chart" style="height:320px"></div>';
    html += '</div>';

    // 混淆矩阵
    html += '<div class="section"><div class="section-title">三路混淆矩阵（行=真实科室，列=预测科室）</div>';
    html += '<div class="conf-grid">' + MODES.map(m => {
      const conf = mc[m].confusion || {};
      let t = '<div class="chart" style="margin:0"><div style="font-size:13px;font-weight:600;margin-bottom:8px;color:' +
        MODE_COLOR[m] + '">' + MODE_FULL[m] + '</div><table class="conf-table">';
      t += '<thead><tr><th class="rowhead">真实\\预测</th>';
      sp.forEach(c => { t += '<th>' + esc(c) + '</th>'; });
      t += '<th>__EMPTY__</th></tr></thead><tbody>';
      sp.forEach(tr => {
        t += '<tr><td class="rowhead">' + esc(tr) + '</td>';
        sp.forEach(pc => {
          const v = (conf[tr] && conf[tr][pc]) || 0;
          t += '<td' + (tr === pc ? ' class="diag"' : '') + '>' + v + '</td>';
        });
        t += '<td>' + ((conf[tr] && conf[tr]['__EMPTY__']) || 0) + '</td></tr>';
      });
      t += '</tbody></table></div>';
      return t;
    }).join('') + '</div></div>';
  }

  // ---------- 2. 纯检索通道命中率（vector vs hybrid，均用跨库可比的余弦相似度判定） ----------
  if (hasRetrieval) {
    html += '<div class="section"><div class="section-title">纯检索通道命中率（无模型，' + rc.n + ' 条）</div>';
    html += '<div class="cards">' + ['vector', 'hybrid'].map(k => {
      const c = k === 'vector' ? '#3370ff' : '#1d9e75';
      const name = k === 'vector' ? '向量检索 vector' : '混合检索 hybrid';
      return '<div class="card"><div class="name">' + name +
        '</div><div class="value" style="color:' + c + '">' + pct(rc[k].accuracy) +
        '</div><div class="tag">对 4 专科库取 top-1 语义相似度最高者为预测</div></div>';
    }).join('') + '</div>';
    html += '<div class="chart" id="retrievalChart" style="height:300px"></div></div>';
  }

  html += '<div class="note">指标口径：单标签 top-1 判定（predicted_label = 模型有序列表第 1 名），空预测记 __EMPTY__ 并算错。Macro-* 为 4 专科算术平均。' +
    modelLabel + '，纯文本路由；检索为 bge-m3 语义向量 + Milvus（BM25+向量 RRF 融合）。</div>';
  app.innerHTML = html;

  // 图表渲染
  function groupedBar(id, seriesArr) {
    const el = document.getElementById(id);
    if (!el) return;
    const chart = echarts.init(el);
    chart.setOption({
      tooltip: { trigger: 'axis', valueFormatter: v => (v * 100).toFixed(2) + '%' },
      legend: { data: seriesArr.map(s => s.name), top: 0 },
      grid: { left: 50, right: 20, bottom: 30, top: 36 },
      xAxis: { type: 'category', data: sp },
      yAxis: { type: 'value', max: 1, axisLabel: { formatter: v => (v * 100) + '%' } },
      series: seriesArr.map(s => ({
        name: s.name, type: 'bar', data: s.data, barWidth: '26%',
        itemStyle: { color: s.color, borderRadius: [4, 4, 0, 0] },
      })),
    });
  }

  if (hasModel) {
    groupedBar('recallChart', MODES.map(m => ({
      name: MODE_FULL[m], color: MODE_COLOR[m],
      data: sp.map(c => (mc[m].per_class && mc[m].per_class[c]) ? mc[m].per_class[c].recall : 0),
    })));
    groupedBar('f1Chart', MODES.map(m => ({
      name: MODE_FULL[m], color: MODE_COLOR[m],
      data: sp.map(c => (mc[m].per_class && mc[m].per_class[c]) ? mc[m].per_class[c].f1 : 0),
    })));
    // 给 recall/f1 图加标题
    echarts.getInstanceByDom(document.getElementById('recallChart'))
      .setOption({ title: { text: '每类 Recall（召回率）', left: 'center', textStyle: { fontSize: 14, fontWeight: 500 } } });
    echarts.getInstanceByDom(document.getElementById('f1Chart'))
      .setOption({ title: { text: '每类 F1 分数', left: 'center', textStyle: { fontSize: 14, fontWeight: 500 } } });
  }

  if (hasRetrieval) {
    groupedBar('retrievalChart', ['vector', 'hybrid'].map(k => ({
      name: k === 'vector' ? '向量检索 vector' : '混合检索 hybrid',
      color: k === 'vector' ? '#3370ff' : '#1d9e75',
      data: sp.map(c => (rc[k].per_class && rc[k].per_class[c]) ? rc[k].per_class[c].recall : 0),
    })));
    echarts.getInstanceByDom(document.getElementById('retrievalChart'))
      .setOption({ title: { text: '每类检索命中率 Recall', left: 'center', textStyle: { fontSize: 14, fontWeight: 500 } } });
  }
}
load();
</script>
</body>
</html>"""


def create_app():
    """创建并返回 FastAPI 应用（8088 端口的独立网页服务）。

    不接入主应用 main.py，保持"原来的代码结构"不变。
    后续要接入主函数时，可在主函数里 import 并调用 start_server()。
    """
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse

    app = FastAPI(title="model-recognition-ability-map")

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return _build_html()

    @app.get("/api/metrics")
    async def metrics():
        if _current_result is None:
            return JSONResponse(
                {"evaluation_kind": "none", "metrics": {}, "descriptions": METRIC_DESCRIPTIONS}
            )
        return JSONResponse(_current_result)

    return app


# ---------------------------------------------------------------------------
# 7. 启动函数（可被主函数调用）
# ---------------------------------------------------------------------------
def start_server(host: str = "127.0.0.1", port: int = 8088) -> None:
    """启动 8088 端口的评估展示网页服务。

    Args:
        host: 监听地址，默认 127.0.0.1。
        port: 端口，默认 8088。
    """
    import uvicorn

    uvicorn.run(create_app(), host=host, port=port, log_level="info")


if __name__ == "__main__":
    # 直接运行本文件时，启动网页服务（此时尚未评估，页面会提示"尚未评估"）。
    start_server()
