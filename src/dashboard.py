from __future__ import annotations

"""Streamlit-панель ML-запусков: только чтение registry.sqlite и data/."""

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import streamlit as st

import storage
from src import dashboard_data, dashboard_view, report

try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover - Plotly входит в runtime-зависимости
    go = None

CONFIG_PATH = "configs/model.yaml"
COLORS = {
    "lgbm": "#2563eb",
    "lgbm_soft": "rgba(37,99,235,0.14)",
    "ets": "#f59e0b",
    "naive": "#94a3b8",
    "actual": "#10b981",
    "danger": "#ef4444",
    "good": "#10b981",
    "purple": "#8b5cf6",
    "muted": "#dbe4ee",
    "ink": "#0f172a",
}
PAGES = (
    "Реестр запусков",
    "Метрики и фолды",
    "Прогноз 6 недель",
    "Аудит и история",
    "Данные и качество",
    "Манифест и хеши",
)
FORECAST_COLUMNS = ("Клиент", "Номенклатура", "Адрес доставки", "Дата")


def _inject_style() -> None:
    """Добавляет яркие стили карточек и подсказок."""
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
        .kpi-card {padding: 0.9rem 1rem; border-radius: 14px; border: 1px solid #dbe4ee; background: linear-gradient(180deg,#ffffff,#f8fbff); box-shadow: 0 1px 2px rgba(15,23,42,.04);}
        .kpi-label {font-size: 0.82rem; color: #475569; margin-bottom: 0.25rem;}
        .kpi-value {font-size: 1.55rem; font-weight: 700; color: #0f172a; line-height: 1.2;}
        .kpi-hint {font-size: 0.75rem; color: #64748b; margin-top: 0.25rem;}
        .kpi-pass {border-color:#86efac; background: linear-gradient(180deg,#f0fdf4,#ecfdf5);}
        .kpi-fail {border-color:#fca5a5; background: linear-gradient(180deg,#fef2f2,#fff7f7);}
        .kpi-pending {border-color:#fcd34d; background: linear-gradient(180deg,#fffbeb,#fffdf5);}
        .insight {padding: 0.85rem 1rem; border-radius: 12px; background:#eff6ff; border:1px solid #bfdbfe; color:#1e3a8a; margin: 0.25rem 0 0.75rem 0;}
        .small-muted {color:#64748b; font-size:0.85rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _load_config(path: str) -> dict[str, Any]:
    """Читает конфигурацию путей без записи в проект."""
    return storage.load_yaml_config(path, required=("paths",))


@st.cache_data(show_spinner=False)
def _load_runs(path: str) -> list[dict[str, Any]]:
    """Читает реестр запусков в режиме только чтения."""
    config = _load_config(path)
    return dashboard_data.read_runs(config["paths"])


def _safe_json(path: str) -> dict[str, Any] | None:
    """Читает JSON, если файл существует и валиден."""
    try:
        target = storage.resolve_writable(path)
    except Exception:
        target = Path(path)
    if not target.is_file():
        return None
    try:
        return storage.read_json(str(target))
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def _load_run(path: str, run_id: str | None) -> dict[str, Any]:
    """Возвращает единый контекст дашборда и реестровые записи запуска."""
    context = report.build_dashboard_context(path, run_id=run_id)
    run = context.get("run") or {}
    rid = str(run.get("run_id") or "")
    config = _load_config(path)
    evals = str(config["paths"].get("evaluations", "data/evaluations"))
    dust = _safe_json(f"{evals}/{rid}_dust.json") if rid else None
    bias = _safe_json(f"{evals}/{rid}_bias_after_asof.json") if rid else None
    evaluation = _safe_json(f"{evals}/{rid}.json") if rid else None
    return {
        "context": context,
        "children": {
            "artifacts": context.get("artifacts") or [],
            "metrics": context.get("metrics") or [],
            "decisions": context.get("decisions") or [],
        },
        "manifest": context.get("manifest") or {},
        "manifest_path": context.get("manifest_path") or report.UNVERIFIED,
        "dust": dust,
        "bias": bias,
        "evaluation": evaluation,
    }


@st.cache_data(show_spinner=False)
def _load_forecast(path: str, run_id: str) -> pd.DataFrame | None:
    """Читает Parquet-прогноз выбранного запуска."""
    config = _load_config(path)
    forecasts = str(config["paths"].get("forecasts", "data/forecasts"))
    frame = storage.read_parquet(f"{forecasts}/{run_id}/forecast_6w.parquet")
    return frame if isinstance(frame, pd.DataFrame) else None


def _fmt_pct(value: Any, digits: int = 2) -> str:
    """Форматирует долю как процент."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(num):
        return "—"
    return f"{num * 100:.{digits}f}%"


def _fmt_num(value: Any) -> str:
    """Форматирует число с пробелами."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(num):
        return "—"
    return f"{num:,.0f}".replace(",", " ")


def _render_kpis(items: list[dict[str, str]]) -> None:
    """Рисует ряд KPI-карточек."""
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        tone = item.get("tone", "neutral")
        cls = "kpi-card"
        if tone == "pass":
            cls += " kpi-pass"
        elif tone == "fail":
            cls += " kpi-fail"
        elif tone == "pending":
            cls += " kpi-pending"
        col.markdown(
            f"""<div class="{cls}">
            <div class="kpi-label">{item.get('label','')}</div>
            <div class="kpi-value">{item.get('value','—')}</div>
            <div class="kpi-hint">{item.get('hint','')}</div>
            </div>""",
            unsafe_allow_html=True,
        )


def _insights(payload: dict[str, Any]) -> list[str]:
    """Формирует короткие человекочитаемые выводы по запуску."""
    context = payload.get("context") or {}
    run = context.get("run") or {}
    overall = (context.get("overall") or {}).get("lightgbm") or {}
    naive = (context.get("overall") or {}).get("naive") or {}
    bias = payload.get("bias") or {}
    dust = payload.get("dust") or {}
    lines: list[str] = []
    wape = overall.get("wape_raw")
    naive_wape = naive.get("wape_raw")
    if wape is not None:
        if naive_wape is not None and float(wape) < float(naive_wape):
            lines.append(f"LightGBM лучше наивного baseline по WAPE ({_fmt_pct(wape)} против {_fmt_pct(naive_wape)}).")
        elif naive_wape is not None:
            lines.append(f"LightGBM не лучше наивного baseline по WAPE ({_fmt_pct(wape)} против {_fmt_pct(naive_wape)}).")
    if bias.get("bias") is not None:
        b = float(bias["bias"])
        direction = "перепрогноз" if b > 0 else "недопрогноз"
        lines.append(f"После среза bias {b:+.2%} ({direction}); WAPE после среза {_fmt_pct(bias.get('wape'))}.")
    if dust.get("dust_share_of_forecast") is not None:
        lines.append(
            f"Dust (прогноз на нулевых фактах) = {_fmt_pct(dust['dust_share_of_forecast'])} массы прогноза; "
            f"bias на ненулевых строках {_fmt_pct(dust.get('bias_nonzero_actual'))}."
        )
    scenario = str(run.get("promo_scenario") or "")
    if scenario == "none":
        lines.append("Сценарий прогноза: без промо — сравнение с фактом, содержащим промо, может завышать ошибку/недопрогноз.")
    ensemble = (context.get("forecast") or {}).get("ensemble_enabled")
    if ensemble is False:
        lines.append("Ансамбль с ETS выключен.")
    elif ensemble is True:
        weight = (context.get("forecast") or {}).get("ensemble_weight")
        lines.append(f"Ансамбль с ETS включён (вес ETS: {weight}).")
    if not lines:
        lines.append("Недостаточно данных для автоматических выводов.")
    return lines[:6]

def _fold_chart(payload: dict[str, Any]) -> Any:
    """Строит WAPE по фолдам из единого контекста дашборда."""
    context = payload.get("context") or {}
    folds = context.get("folds") or []
    labels, lgbm, ets, naive = [], [], [], []
    for row in folds:
        if not isinstance(row, dict):
            continue
        labels.append(f"fold {row.get('fold')}")
        lgbm.append(dashboard_view.number_value(row.get("lgbm_wape")))
        ets.append(dashboard_view.number_value(row.get("ets_wape")))
        naive.append(dashboard_view.number_value(row.get("naive_wape")))
    if not labels or go is None:
        return None
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=lgbm, name="LightGBM", marker_color=COLORS["lgbm"], text=[_fmt_pct(v) for v in lgbm], textposition="outside"))
    if any(v is not None for v in ets):
        fig.add_trace(go.Bar(x=labels, y=ets, name="ETS", marker_color=COLORS["ets"], text=[_fmt_pct(v) for v in ets], textposition="outside"))
    if any(v is not None for v in naive):
        fig.add_trace(go.Bar(x=labels, y=naive, name="Наивный (lag 7)", marker_color=COLORS["naive"], text=[_fmt_pct(v) for v in naive], textposition="outside"))
    fig.add_hline(y=0.35, line_dash="dash", line_color=COLORS["danger"], annotation_text="порог 0.35", annotation_position="top left")
    fig.update_layout(title="WAPE по фолдам (ниже — лучше)", barmode="group", yaxis_tickformat=".0%", yaxis_title="WAPE", template="plotly_white", height=420,
                      margin={"l": 40, "r": 20, "t": 60, "b": 40}, legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0})
    return fig


def _overall_chart(context: dict[str, Any]) -> Any:
    """Сравнение средних метрик LightGBM/ETS/naive."""
    overall = context.get("overall") or {}
    models = [("LightGBM", overall.get("lightgbm") or {}, COLORS["lgbm"]), ("ETS", overall.get("ets") or {}, COLORS["ets"]), ("Наивный", overall.get("naive") or {}, COLORS["naive"])]
    metrics = [("WAPE", "wape_raw"), ("MASE", "mase_raw")]
    fig = go.Figure()
    for name, values, color in models:
        y = [dashboard_view.number_value(values.get(key)) for _, key in metrics]
        if all(v is None for v in y):
            continue
        fig.add_trace(go.Bar(name=name, x=[m for m, _ in metrics], y=y, marker_color=color, text=[_fmt_pct(v) if m == "WAPE" else (f"{v:.3f}" if v is not None else "—") for (m, _), v in zip(metrics, y)], textposition="outside"))
    fig.update_layout(title="Средние метрики по фолдам", barmode="group", template="plotly_white", height=360, margin={"l": 40, "r": 20, "t": 60, "b": 40},
                      legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0})
    return fig


def _bias_chart(payload: dict[str, Any]) -> Any:
    """График bias по фолдам/после среза."""
    context = payload.get("context") or {}
    folds = context.get("folds") or []
    labels, vals = [], []
    # fold_predictions bias from dust? not stored per fold; use overall dust and post-cutoff
    dust = payload.get("dust") or {}
    bias_after = (payload.get("bias") or {}).get("bias")
    if dust.get("bias_total") is not None:
        labels.append("Фолды (total)")
        vals.append(float(dust["bias_total"]))
    if dust.get("bias_nonzero_actual") is not None:
        labels.append("Фолды (nonzero)")
        vals.append(float(dust["bias_nonzero_actual"]))
    if bias_after is not None:
        labels.append("После среза")
        vals.append(float(bias_after))
    if not labels or go is None:
        return None
    colors = [COLORS["danger"] if v > 0 else COLORS["lgbm"] for v in vals]
    fig = go.Figure(go.Bar(x=labels, y=vals, marker_color=colors, text=[f"{v:+.2%}" for v in vals], textposition="outside"))
    fig.add_hline(y=0, line_color="#334155")
    fig.update_layout(title="Bias ( + перепрогноз / - недопрогноз )", yaxis_tickformat=".0%", template="plotly_white", height=340,
                      margin={"l": 40, "r": 20, "t": 60, "b": 40})
    return fig


def _fold_wape_bias_chart(payload: dict[str, Any]) -> Any:
    """Комбинированный график WAPE и Bias по фолдам (entity_week)."""
    evaluation = payload.get("evaluation") or {}
    rows = ((evaluation.get("bias_diagnostics") or {}).get("rows") or [])
    selected = None
    for row in rows:
        if row.get("stage") == "raw_model" and row.get("level") == "entity_week":
            selected = row
            break
    if selected is None and rows:
        selected = rows[0]
    folds = (selected or {}).get("folds") or []
    if not folds or go is None:
        return None
    labels = [f"fold {int(f.get('fold', i + 1))}" for i, f in enumerate(folds)]
    wapes = [dashboard_view.number_value(f.get("wape")) for f in folds]
    biases = [dashboard_view.number_value(f.get("bias")) for f in folds]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="WAPE",
            x=labels,
            y=wapes,
            marker_color="#ef4444",
            text=[_fmt_pct(v) for v in wapes],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Bias",
            x=labels,
            y=biases,
            marker_color="#2563eb",
            text=[f"{v:+.2%}" if v is not None else "—" for v in biases],
            textposition="outside",
        )
    )
    fig.add_hline(y=0, line_color="#334155", line_width=1)
    fig.add_hline(y=0.35, line_dash="dash", line_color="#f97316", annotation_text="порог WAPE 0.35", annotation_position="top left")
    last = folds[-1]
    tail = (
        f"Хвост fold {int(last.get('fold', len(folds)))}: "
        f"WAPE {_fmt_pct(last.get('wape'))}, "
        f"Bias {f'{float(last.get('bias')):+.2%}' if last.get('bias') is not None else '—'}"
    )
    fig.update_layout(
        title=f"WAPE и Bias по фолдам (entity_week, raw_model)<br><sup>{tail}</sup>",
        barmode="group",
        yaxis_tickformat=".0%",
        template="plotly_white",
        height=440,
        margin={"l": 40, "r": 20, "t": 90, "b": 40},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
    )
    return fig


def _dust_chart(payload: dict[str, Any]) -> Any:
    """Диаграмма dust/zero состава."""
    dust = payload.get("dust") or {}
    if not dust or go is None:
        return None
    zero = dust.get("zero_actual_rows")
    nonzero = dust.get("nonzero_actual_rows")
    pred_zero = dust.get("forecast_sum_on_zero_actual")
    pred_total = dust.get("pred_total")
    pred_nonzero = (float(pred_total) - float(pred_zero)) if pred_total is not None and pred_zero is not None else None
    if None in (zero, nonzero, pred_zero, pred_nonzero):
        return None
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Строки (кол-во)", x=["Нулевой факт", "Ненулевой факт"], y=[zero, nonzero], marker_color=["#fca5a5", "#86efac"], text=[zero, nonzero], textposition="outside"))
    fig.add_trace(go.Bar(name="Масса прогноза", x=["Нулевой факт (dust)", "Ненулевой факт"], y=[pred_zero, pred_nonzero], marker_color=["#fb7185", "#3b82f6"], text=[_fmt_num(pred_zero), _fmt_num(pred_nonzero)], textposition="outside"))
    fig.update_layout(title="Где лежит прогноз: нулевые vs ненулевые факты (folds)", barmode="group", template="plotly_white", height=360,
                      margin={"l": 40, "r": 20, "t": 60, "b": 40}, legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0})
    return fig


def _coverage_chart(context: dict[str, Any]) -> Any:
    """Столбчатая диаграмма покрытия 80% по фолдам."""
    coverage = context.get("coverage") or {}
    folds = coverage.get("by_fold") or []
    if not folds or go is None:
        return None
    labels = [f"fold {row.get('fold')}" for row in folds]
    raw = []
    for row in folds:
        value = dashboard_view.number_value(row.get("raw") if row.get("raw") is not None else row.get("value"))
        raw.append((value / 100.0) if value is not None and value > 1 else value)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=raw, name="Покрытие 80%", marker_color="#8b5cf6", text=[_fmt_pct(v) for v in raw], textposition="outside"))
    target = dashboard_view.number_value(coverage.get("target_raw") or coverage.get("target"))
    if target is not None:
        t = target / 100.0 if target > 1 else target
        fig.add_hline(y=t, line_dash="dash", line_color=COLORS["danger"], annotation_text=f"цель {t:.0%}", annotation_position="top left")
    fig.update_layout(title="Покрытие 80% интервала по фолдам", yaxis_tickformat=".0%", template="plotly_white", height=340,
                      margin={"l": 40, "r": 20, "t": 60, "b": 40})
    return fig


def _importance_chart(context: dict[str, Any]) -> Any:
    """Горизонтальный bar chart для топ-признаков."""
    importance = context.get("feature_importance") or {}
    rows = list(importance.get("rows") or [])[:10]
    if not rows or go is None:
        return None
    labels = [str(row.get("feature")) for row in reversed(rows)]
    values = [dashboard_view.number_value(row.get("raw")) for row in reversed(rows)]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=values, y=labels, orientation="h", marker_color="#0ea5e9", text=[_fmt_num(v) for v in values], textposition="outside"))
    fig.update_layout(title="Топ-10 признаков по важности", template="plotly_white", height=max(320, 34 * len(labels) + 100),
                      margin={"l": 40, "r": 30, "t": 60, "b": 40})
    return fig


def _segment_chart(context: dict[str, Any]) -> Any:
    """Показывает сегменты с самым высоким WAPE."""
    segments = (context.get("segments") or {}).get("rows") or []
    if not segments or go is None:
        return None
    top = []
    for row in segments:
        value = dashboard_view.number_value(row.get("wape"))
        if value is not None:
            top.append((str(row.get("segment") or "—"), value))
    top = sorted(top, key=lambda x: x[1], reverse=True)[:12]
    if not top:
        return None
    labels = [item[0] for item in reversed(top)]
    values = [item[1] for item in reversed(top)]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=values, y=labels, orientation="h", marker_color=["#ef4444" if v > 0.35 else "#f59e0b" if v > 0.2 else "#10b981" for v in values],
                         text=[_fmt_pct(v) for v in values], textposition="outside"))
    fig.add_vline(x=0.35, line_dash="dash", line_color="#64748b", annotation_text="0.35", annotation_position="top left")
    fig.update_layout(title="Худшие сегменты по WAPE (топ-12)", xaxis_tickformat=".0%", template="plotly_white", height=max(360, 32 * len(labels) + 120),
                      margin={"l": 40, "r": 30, "t": 60, "b": 40})
    return fig

def _status_badge(status: str) -> None:
    """Показывает статус встроенным элементом Streamlit."""
    label = dashboard_view.status_label(status)
    if status == "PASS":
        st.success(label)
    elif status == "FAIL":
        st.error(label)
    else:
        st.warning(label)


def _kpi_block(payload: dict[str, Any]) -> None:
    context = payload.get("context") or {}
    run = context.get("run") or {}
    acc = (context.get("acceptance") or {}).get("status")
    lgbm = ((context.get("overall") or {}).get("lightgbm")) or {}
    coverage = context.get("coverage") or {}
    bias = payload.get("bias") or {}
    dust = payload.get("dust") or {}
    cov_raw = coverage.get("overall_raw")
    target = coverage.get("target_raw")
    cov_tone = "neutral"
    if cov_raw is not None:
        cov_tone = "pass" if (target is None or float(cov_raw) >= float(target)) else "fail"
    items = [
        {"label": "Приёмка", "value": dashboard_view.status_label(acc), "hint": "статус запуска", "tone": dashboard_view.status_tone(acc)},
        {"label": "WAPE (LightGBM)", "value": str(lgbm.get("wape_display") or "—"), "hint": "среднее по фолдам, ниже лучше", "tone": "fail" if (dashboard_view.number_value(lgbm.get("wape_raw")) or 1) > 0.35 else "pass"},
        {"label": "MASE", "value": str(lgbm.get("mase_display") or "—"), "hint": "< 1 лучше наивного", "tone": "pass" if (dashboard_view.number_value(lgbm.get("mase_raw")) or 99) < 1 else "fail"},
        {"label": "Bias после среза", "value": _fmt_pct(bias.get("bias")), "hint": "+ перепрогноз / - недопрогноз", "tone": "fail" if abs(float(bias.get("bias") or 0)) > 0.15 else "pass" if bias.get("bias") is not None else "neutral"},
        {"label": "Dust (нули)", "value": _fmt_pct(dust.get("dust_share_of_forecast")), "hint": "доля прогноза на нулевых фактах", "tone": "fail" if float(dust.get("dust_share_of_forecast") or 0) > 0.2 else "pass" if dust.get("dust_share_of_forecast") is not None else "neutral"},
        {"label": "Coverage 80%", "value": str(coverage.get("overall") or "—"), "hint": f"цель {coverage.get('target') or '—'}", "tone": cov_tone},
    ]
    _render_kpis(items)
    st.caption(f"Run: `{run.get('run_id','—')}` · as_of: {run.get('as_of','—')} · метрика: {run.get('metric_display') or run.get('metric','—')} · сценарий промо: {run.get('promo_scenario','—')}")


def _page_runs(payload: dict[str, Any], runs: list[dict[str, Any]]) -> None:
    st.header("1. Реестр запусков и статус")
    _kpi_block(payload)
    context = payload["context"]
    run = context["run"]
    insights = _insights(payload)
    st.markdown('<div class="insight"><b>Коротко по запуску:</b><br>' + "<br>".join(f"• {line}" for line in insights) + "</div>", unsafe_allow_html=True)
    if runs:
        st.subheader("Все запуски")
        st.dataframe(pd.DataFrame(report._run_status_rows(runs)), width="stretch", hide_index=True)
    else:
        st.warning("registry.sqlite пуст или отсутствует; данные взяты из latest_model.")
    st.subheader("Параметры выбранного запуска")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Статус запуска", str(run.get("launch_status_display") or run.get("launch_status", report.UNVERIFIED)))
    c2.metric("Статус прогноза", str(run.get("forecast_status_display") or run.get("forecast_status", report.UNVERIFIED)))
    c3.metric("Приёмка", dashboard_view.status_label(context["acceptance"]["status"]))
    c4.metric("Выборка", "иллюстративная" if run.get("sampled") else "полная")
    st.write({
        "run_id": run.get("run_id"), "flow_run_id": run.get("flow_run_id"), "as_of": run.get("as_of"),
        "metric": f"{run.get('metric_display') or run.get('metric')} ({run.get('metric')})",
        "created_at": run.get("created_at"), "promo_scenario": run.get("promo_scenario"),
    })
    if run.get("warnings"):
        st.warning("; ".join(str(item) for item in run["warnings"]))
    with st.expander("Артефакты реестра", expanded=False):
        artifacts = payload["children"]["artifacts"]
        st.dataframe(pd.DataFrame(artifacts), width="stretch", hide_index=True) if artifacts else st.info("Артефакты в реестре отсутствуют.")
    with st.expander("Решения человека", expanded=False):
        decisions = payload["children"]["decisions"]
        st.dataframe(pd.DataFrame(decisions), width="stretch", hide_index=True) if decisions else st.info("Решения по запуску не зафиксированы.")


def _page_metrics(payload: dict[str, Any]) -> None:
    st.header("2. Метрики и диагностика")
    _kpi_block(payload)
    context = payload["context"]
    overall = context["overall"]
    rows = [{"Модель": name, "WAPE": values.get("wape_display"), "MASE": values.get("mase_display"), "MAE": values.get("mae_display"), "RMSE": values.get("rmse_display")}
            for name, values in (("LightGBM", overall.get("lightgbm", {})), ("ETS", overall.get("ets", {})), ("Наивный прогноз", overall.get("naive", {})))]
    st.subheader("Средние метрики")
    overall_chart = _overall_chart(context)
    if overall_chart is not None:
        st.plotly_chart(overall_chart, width="stretch")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    _status_badge(context["acceptance"]["status"])
    if context["acceptance"]["reasons"]:
        st.error("; ".join(context["acceptance"]["reasons"]))
    if context["acceptance"]["checks"]:
        st.dataframe(pd.DataFrame([{"Проверка": row["name"], "Факт": row["actual"], "Порог": row["target"], "Статус": row.get("status_display") or row["status"]} for row in context["acceptance"]["checks"]]), width="stretch", hide_index=True)

    st.subheader("Почему WAPE высокий: разбор по данным")
    causes = context.get("wape_causes") or dashboard_view.wape_cause_rows(context)
    st.dataframe(pd.DataFrame(causes), width="stretch", hide_index=True)
    st.caption("Выводы построены по артефактам выбранного запуска и не меняют прогноз.")

    st.subheader("Горизонт (v2 passport)")
    hp = context.get("horizon_passport") or {}
    hp_rows = hp.get("rows") or []
    if hp_rows:
        st.dataframe(pd.DataFrame(hp_rows), use_container_width=True)
        st.caption(hp.get("identity","WAPE_pct = nonzero_component_pp + zero_component_pp"))
    else:
        st.caption("Паспорт горизонта не найден для выбранного run.")

    st.subheader("Пол/шум WAPE (M1–M3, proxy)")
    nf = context.get("noise_floor") or {}
    if nf.get("run_id"):
        m1=nf.get("m1") or {}; m2=nf.get("m2") or {}; m3=nf.get("m3") or {}
        rows=[
            {"Метод":"M1 Реплики entity×ISO-week (>=2 лет)","Тип":"lower-bound proxy","Значение %":m1.get("wape_total_pct"),"Детали":f"coverage {m1.get('coverage_pct')}%"},
            {"Метод":"M2 Realized q50","Тип":"realized model error","Значение %":m2.get("realized_q50_wape_pct"),"Детали":"|y-q50|/A"},
            {"Метод":"M2 Coverage q50 (raw)","Тип":"quantile diagnostic","Значение %":m2.get("realized_q50_wape_pct"),"Детали":"realized q50 WAPE; coverage/PIT см. JSON"},
            {"Метод":"M3 Tweedie median (reference)","Тип":"upper-bound proxy","Значение %":m3.get("reference_m3_total_pct"),"Детали":f"zero_share {m3.get('zero_share_pct')}%"},
            {"Метод":"Алгебраический пол WAPE-|BIAS|","Тип":"algebraic","Значение %":nf.get("algebraic_floor_wape_minus_abs_bias_pct"),"Детали":f"WAPE {nf.get('wape_pct')}% BIAS {nf.get('bias_pct')}%"},
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        v=nf.get("verdict") or {}
        st.info(f"Достижимость 35%: {v.get('achievability_35pct','')} — {v.get('text','')}")
        st.caption("Диагностика proxy. Не меняет модель/метрику. M2 integral не является realized floor.")
    else:
        st.caption("Отчёт не найден. Запустите «Пол WAPE (диагностика)» в блоке ML.")

    st.subheader("Вклад в ошибку")
    ec = context.get("error_contribution") or {}
    st.caption(
        "contribution_pp(bucket) = (Σ|y|_bucket/Σ|y|_total)·WAPE_bucket·100; "
        "приоритет по вкладу в п.п., не по WAPE бакета. Сумма вкладов = WAPE_total (невязка < 1e-9)."
    )
    cA, cB = st.columns(2)
    cA.metric("WAPE total, п.п.", _fmt_num(ec.get("WAPE_total_pp")))
    cB.metric("Порог acceptance, п.п.", _fmt_num(ec.get("acceptance_wape_pp")))
    ranking = ec.get("priority_ranking") or []
    if ranking:
        st.dataframe(pd.DataFrame([{
            "Приоритет": r.get("priority_by_pp"),
            "Разрез": r.get("dimension"),
            "Бакет": r.get("bucket"),
            "Вклад, п.п.": r.get("contribution_pp"),
            "Доля ошибки, %": r.get("share_of_total_error_pct"),
            "WAPE бакета, %": r.get("WAPE_bucket_pp"),
            "Нужный WAPE для acceptance, %": r.get("WAPE_needed_for_acceptance_pp"),
            "N": r.get("rows"),
            "Σy": r.get("sum_y"),
        } for r in ranking[:20]]), width="stretch", hide_index=True)
        for dim in ec.get("dimensions") or []:
            with st.expander(f"Разрез: {dim.get('dimension')} (невязка { _fmt_num(dim.get('residual_pp')) } п.п.)", expanded=False):
                st.dataframe(pd.DataFrame([{
                    "Приоритет": row.get("priority_by_pp"),
                    "Бакет": row.get("bucket"),
                    "N": row.get("rows"),
                    "Σy": row.get("sum_y"),
                    "Доля факта, %": (float(row.get("weight_share_of_actual")) * 100.0) if row.get("weight_share_of_actual") is not None else None,
                    "WAPE бакета, %": (float(row.get("WAPE_bucket")) * 100.0) if row.get("WAPE_bucket") is not None else None,
                    "Вклад, п.п.": row.get("contribution_pp"),
                    "Доля ошибки, %": row.get("share_of_total_error_pct"),
                    "Нужный WAPE для acceptance, %": row.get("WAPE_needed_for_acceptance_pp"),
                } for row in dim.get("rows") or []]), width="stretch", hide_index=True)
    else:
        st.info("Разрез вклада не рассчитан (запустите ml-evaluate).")

    fig = _fold_wape_bias_chart(payload)
    if fig is not None:
        st.subheader("Хвостовой фолд: WAPE и Bias")
        st.plotly_chart(fig, width="stretch")
        st.caption("WAPE и Bias рассчитаны по fold-метрикам entity_week (raw_model) из evaluation; хвост — последний fold.")

    c1, c2 = st.columns(2)
    with c1:
        fig = _fold_chart(payload)
        if fig is not None:
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Метрики фолдов отсутствуют.")
    with c2:
        fig = _bias_chart(payload)
        if fig is not None:
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Нет данных для bias-графика.")

    c3, c4 = st.columns(2)
    with c3:
        fig = _dust_chart(payload)
        if fig is not None:
            st.plotly_chart(fig, width="stretch")
            dust = payload.get("dust") or {}
            st.caption(f"Dust share: {_fmt_pct(dust.get('dust_share_of_forecast'))}. Прогноз на нулевых: {_fmt_num(dust.get('forecast_sum_on_zero_actual'))}.")
        else:
            st.info("Dust-диагностика не найдена (запустите ml-bias / dust report).")
    with c4:
        st.subheader("Покрытие интервалов")
        fig = _coverage_chart(context)
        if fig is not None:
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Покрытие 80% не рассчитано.")

    st.subheader("Фолды (таблица)")
    if context["folds"]:
        st.dataframe(pd.DataFrame(context["folds"]), width="stretch", hide_index=True)

    st.subheader("Сегменты")
    segments = context["segments"]
    if segments["rows"]:
        st.caption(f"Показано {len(segments['rows'])} из {segments['total']} сегментов.")
        seg_chart = _segment_chart(context)
        if seg_chart is not None:
            st.plotly_chart(seg_chart, width="stretch")
        st.dataframe(pd.DataFrame(segments["rows"]), width="stretch", hide_index=True)
    else:
        st.info("Сегментные метрики отсутствуют.")

    st.subheader("Важность признаков")
    importance = context["feature_importance"]
    if importance["rows"]:
        imp_chart = _importance_chart(context)
        if imp_chart is not None:
            st.plotly_chart(imp_chart, width="stretch")
        st.dataframe(pd.DataFrame([{"Признак": row["feature"], "Важность": row["importance"], "Доля": row["share"]} for row in importance["rows"]]), width="stretch", hide_index=True)
    else:
        st.info(importance.get("reason", "Нет данных"))

    st.subheader("Метрики реестра")
    metric_rows = dashboard_view.registry_metric_rows(context.get("metrics") or [])
    st.dataframe(pd.DataFrame(metric_rows), width="stretch", hide_index=True) if metric_rows else st.info("Метрики реестра отсутствуют.")

def _actual_after_cutoff(config_path: str, context: dict[str, Any], metric: str, filtered: pd.DataFrame) -> pd.Series:
    """Возвращает фактические продажи после среза по выбранной метрике."""
    try:
        config = _load_config(config_path)
        source = str(config["paths"].get("cleaned_fact", "data/cleaned_fact.parquet"))
        facts = storage.read_parquet(source)
    except Exception:
        return pd.Series(dtype="float64")
    if not isinstance(facts, pd.DataFrame) or facts.empty:
        return pd.Series(dtype="float64")
    actual_col = report.METRIC_COLUMNS.get(metric, report.METRIC_COLUMNS["units"])[0]
    if "Дата" not in facts.columns or actual_col not in facts.columns:
        return pd.Series(dtype="float64")
    work = facts.copy()
    work["Дата"] = pd.to_datetime(work["Дата"], errors="coerce")
    work[actual_col] = pd.to_numeric(work[actual_col], errors="coerce").fillna(0.0)
    work = work.dropna(subset=["Дата"])
    entity_keys = [name for name in FORECAST_COLUMNS[:3] if name in work.columns and name in filtered.columns]
    if entity_keys:
        entities = filtered[entity_keys].drop_duplicates()
        work = work.merge(entities, on=entity_keys, how="inner")
    scenario = str((context.get("run") or {}).get("promo_scenario") or "historical").strip().lower()
    if scenario == "none":
        promo_col = str((config.get("columns") or {}).get("promo") or "Вид операции (промо)")
        if promo_col in work.columns:
            promo = work[promo_col].astype("string").fillna("").str.strip().ne("")
            work = work[~promo]
    as_of_raw = (context.get("run") or {}).get("as_of")
    as_of = pd.to_datetime(as_of_raw, errors="coerce")
    if pd.isna(as_of):
        return pd.Series(dtype="float64")
    as_of = pd.Timestamp(as_of).normalize()
    horizon_end = pd.to_datetime(filtered["Дата"], errors="coerce").max()
    if pd.isna(horizon_end):
        return pd.Series(dtype="float64")
    window = work[(work["Дата"] > as_of) & (work["Дата"] <= horizon_end)]
    if window.empty:
        return pd.Series(dtype="float64")
    return window.groupby("Дата")[actual_col].sum().sort_index()


def _filtered_forecast(frame: pd.DataFrame) -> pd.DataFrame:
    """Применяет фильтры Клиент/Номенклатура/Адрес доставки и период."""
    work = frame.copy()
    filters = st.columns(3)
    for column, container in zip(FORECAST_COLUMNS[:3], filters):
        options = sorted(str(value) for value in work[column].dropna().unique()) if column in work.columns else []
        chosen = container.multiselect(column, options, placeholder="Все")
        if chosen and column in work.columns:
            work = work.loc[work[column].astype(str).isin(chosen)]
    dates = pd.to_datetime(work["Дата"], errors="coerce")
    valid = dates.dropna()
    if valid.empty:
        return work.iloc[0:0]
    start, end = valid.min().date(), valid.max().date()
    period = st.date_input("Период", value=(start, end), min_value=start, max_value=end)
    if isinstance(period, tuple) and len(period) == 2:
        left, right = pd.Timestamp(period[0]), pd.Timestamp(period[1])
        work = work.loc[(dates >= left) & (dates <= right)]
    return work


def _page_forecast(payload: dict[str, Any], frame: pd.DataFrame | None, config_path: str = CONFIG_PATH) -> None:
    st.header("3. Прогноз 6 недель (сравнение с фактом)")
    _kpi_block(payload)
    if frame is None or frame.empty:
        st.warning("Файл forecast_6w.parquet отсутствует или пуст.")
        return
    if go is None:
        st.warning("Plotly не установлен: график прогноза недоступен.")
        return
    missing = [name for name in FORECAST_COLUMNS if name not in frame.columns]
    if missing:
        st.error(f"В прогнозе нет колонок: {', '.join(missing)}")
        return
    metric = st.selectbox("Метрика", ("units", "kg", "amount"), format_func=lambda value: {"units": "шт", "kg": "кг", "amount": "сумма без НДС"}[value])
    columns = report.METRIC_COLUMNS[metric]
    target, lower, upper = columns[1], columns[2], columns[3]
    required = [target, lower, upper]
    if any(name not in frame.columns for name in required):
        st.error(f"В прогнозе нет колонок: {', '.join(required)}")
        return
    work = _filtered_forecast(frame)
    if work.empty:
        st.warning("По выбранным фильтрам строк нет.")
        return
    dates = pd.to_datetime(work["Дата"], errors="coerce")
    work = work.assign(_date=dates).dropna(subset=["_date"])
    by_date = work.groupby("_date", as_index=False)[required].sum().sort_values("_date")
    actual = _actual_after_cutoff(config_path, payload.get("context") or {}, metric, work)
    actual_by_date = pd.DataFrame()
    if not actual.empty:
        actual_by_date = actual.rename("Факт").reset_index()
        date_col = "Дата" if "Дата" in actual_by_date.columns else actual_by_date.columns[0]
        actual_by_date = actual_by_date.rename(columns={date_col: "_date"})

    total = float(work[target].sum())
    metrics = st.columns(4)
    metrics[0].metric("Суммарный прогноз", _fmt_num(total))
    if not actual_by_date.empty:
        compared = by_date.merge(actual_by_date, on="_date", how="inner")
        actual_sum = float(compared["Факт"].sum()) if not compared.empty else float(actual_by_date["Факт"].sum())
        metrics[1].metric("Факт после среза", _fmt_num(actual_sum))
        if not compared.empty and actual_sum > 0:
            err = (compared[target] - compared["Факт"]).to_numpy(dtype=float)
            denom = float(abs(compared["Факт"].to_numpy(dtype=float)).sum())
            wape = float(abs(err).sum() / denom) if denom > 0 else None
            bias = float(err.sum() / denom) if denom > 0 else None
            metrics[2].metric("WAPE (факт vs прогноз)", _fmt_pct(wape))
            metrics[3].metric("Bias ( + перепрогноз)", f"{bias:+.2%}" if bias is not None else "—")
        else:
            metrics[2].metric("WAPE (факт vs прогноз)", "—")
            metrics[3].metric("Совпадающих дат", "0")
    else:
        metrics[1].metric("Факт после среза", "нет данных")
        metrics[2].metric("WAPE (факт vs прогноз)", "—")
        metrics[3].metric("Bias", "—")

    y_candidates = [float(by_date[target].max()) if not by_date.empty else 0.0]
    upper_max = float(by_date[upper].max()) if not by_date.empty else 0.0
    if not actual_by_date.empty:
        y_candidates.append(float(actual_by_date["Факт"].max()))
    y_max = max(y_candidates) if y_candidates else 0.0
    clip_upper = upper_max > y_max * 4 and y_max > 0
    y_limit = y_max * 1.25 if clip_upper else None
    display_upper = by_date[upper].clip(upper=y_limit) if y_limit else by_date[upper]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=by_date["_date"], y=by_date[lower], line={"width": 0}, showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=by_date["_date"], y=display_upper, fill="tonexty", fillcolor="rgba(37,99,235,0.12)", line={"width": 0}, name="Интервал 80%", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=by_date["_date"], y=by_date[target], mode="lines+markers", name="Прогноз", line={"color": COLORS["lgbm"], "width": 3}, marker={"size": 6}, hovertemplate="Прогноз: %{y:,.0f}<extra></extra>"))
    if not actual_by_date.empty:
        fig.add_trace(go.Scatter(x=actual_by_date["_date"], y=actual_by_date["Факт"], mode="lines+markers", name="Факт после среза", line={"color": COLORS["actual"], "width": 2.5}, marker={"size": 7, "symbol": "diamond"}, hovertemplate="Факт: %{y:,.0f}<extra></extra>"))
    fig.update_layout(title=f"{target}: прогноз vs факт", template="plotly_white", height=460, margin={"l": 54, "r": 24, "t": 60, "b": 44},
                      hovermode="x unified", legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.5, "xanchor": "center"},
                      xaxis={"showgrid": False}, yaxis={"tickformat": ",.0f", "rangemode": "tozero", "gridcolor": "#e8eef3"})
    if y_limit is not None:
        fig.update_yaxes(range=[0, y_limit])
    st.plotly_chart(fig, width="stretch")
    if clip_upper:
        st.caption("Верхний край 80% интервала обрезан по шкале для читаемости.")
    if actual_by_date.empty:
        st.caption("Факт после среза не найден для выбранных фильтров/метрики (или даты ещё не наступили).")

    # Cumulative chart
    cum = by_date[["_date", target]].copy()
    cum["Прогноз накопл."] = cum[target].cumsum()
    if not actual_by_date.empty:
        cum = cum.merge(actual_by_date[["_date", "Факт"]], on="_date", how="left")
        cum["Факт накопл."] = cum["Факт"].cumsum()
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=cum["_date"], y=cum["Прогноз накопл."], mode="lines+markers", name="Прогноз накопл.", line={"color": COLORS["lgbm"], "width": 3}))
    if "Факт накопл." in cum.columns and cum["Факт накопл."].notna().any():
        fig2.add_trace(go.Scatter(x=cum["_date"], y=cum["Факт накопл."], mode="lines+markers", name="Факт накопл.", line={"color": COLORS["actual"], "width": 3}))
    fig2.update_layout(title="Накопительный итог: прогноз vs факт", template="plotly_white", height=360, margin={"l": 50, "r": 20, "t": 60, "b": 40},
                       hovermode="x unified", yaxis={"tickformat": ",.0f", "gridcolor": "#e8eef3"})
    st.plotly_chart(fig2, width="stretch")

    context = payload.get("context") or {}
    forecast_context = context.get("forecast") or {}
    context_metric = str(context.get("metric") or "units")
    ets_weekly = forecast_context.get("ets_weekly") or []
    if ets_weekly and metric == context_metric:
        weekly = pd.DataFrame(ets_weekly)
        weekly["_week_end"] = pd.to_datetime(weekly["week_end"], errors="coerce")
        weekly["lgbm_value"] = pd.to_numeric(weekly.get("lgbm_value"), errors="coerce")
        weekly["ets_value"] = pd.to_numeric(weekly.get("ets_value"), errors="coerce")
        weekly["ensemble_value"] = pd.to_numeric(weekly.get("ensemble"), errors="coerce").fillna(weekly["lgbm_value"])
        weekly = weekly.dropna(subset=["_week_end"])
        if not weekly.empty:
            ensemble_on = bool(forecast_context.get("ensemble_enabled"))
            wf = go.Figure()
            final_values = weekly["ensemble_value"] if ensemble_on else weekly["lgbm_value"]
            wf.add_trace(go.Scatter(x=weekly["_week_end"], y=final_values, mode="lines+markers", name="Итоговый прогноз" + (" (ансамбль)" if ensemble_on else ""), line={"color": COLORS["lgbm"], "width": 4}, marker={"size": 9}, fill="tozeroy", fillcolor="rgba(37,99,235,0.08)"))
            if ensemble_on:
                wf.add_trace(go.Scatter(x=weekly["_week_end"], y=weekly["lgbm_value"], mode="lines+markers", name="LightGBM до ансамбля", line={"color": "#64748b", "width": 2, "dash": "dash"}))
            wf.add_trace(go.Scatter(x=weekly["_week_end"], y=weekly["ets_value"], mode="lines+markers", name="ETS (бенчмарк)", line={"color": COLORS["ets"], "width": 2, "dash": "dot"}))
            wf.update_layout(title="Недельный итог: LightGBM / ETS / ансамбль", template="plotly_white", height=420, margin={"l": 50, "r": 20, "t": 60, "b": 40}, hovermode="x unified", yaxis={"gridcolor": "#e8eef3"})
            st.plotly_chart(wf, width="stretch")
            st.caption(f"Сумма ETS за 6 недель: {forecast_context.get('ets_total')}. " + (f"Вес ETS в ансамбле: {forecast_context.get('ensemble_weight')}." if ensemble_on else "Ансамбль выключен."))
    elif forecast_context.get("ets_reason"):
        st.caption(f"ETS: {forecast_context.get('ets_reason')}.")

    st.subheader("Сумма по датам")
    table = by_date.copy()
    if not actual_by_date.empty:
        table = by_date.merge(actual_by_date, on="_date", how="left")
        table["Отклонение прогноз-факт"] = table[target] - table["Факт"]
        table["Ошибка %"] = np.where(table["Факт"].abs() > 0, (table[target] - table["Факт"]) / table["Факт"], np.nan)
    st.dataframe(table, width="stretch", hide_index=True)
    with st.expander("Отфильтрованные строки прогноза", expanded=False):
        st.dataframe(work.drop(columns=["_date"]), width="stretch", hide_index=True)


def _page_audit(payload: dict[str, Any]) -> None:
    st.header("4. Аудит утечек и достаточность истории")
    _kpi_block(payload)
    context = payload["context"]
    audit = context["audit"]
    st.subheader("Аудит утечек")
    _status_badge(audit["status"])
    if audit.get("reason"):
        st.info(audit["reason"])
    if audit.get("blocking"):
        st.error(f"Блокирующие проверки: {', '.join(audit['blocking'])}")
    if audit["checks"]:
        st.dataframe(pd.DataFrame([{"Проверка": row.get("name_display") or row["name"], "Статус": row.get("status_display") or row["status"]} for row in audit["checks"]]), width="stretch", hide_index=True)
    st.subheader("Post-hoc признаки")
    post_hoc = context["post_hoc"]
    _status_badge(post_hoc["status"])
    if post_hoc["note"]:
        st.info(post_hoc["note"])
    if post_hoc["rows"]:
        st.dataframe(pd.DataFrame([{"Область": row["scope"], "Признак": row["feature"], "Статус": row["status"]} for row in post_hoc["rows"]]), width="stretch", hide_index=True)
    if post_hoc["errors"]:
        st.error("; ".join(post_hoc["errors"]))
    st.subheader("Согласование иерархии")
    reconciliation = context["reconciliation"]
    _status_badge(reconciliation["status"])
    cols = st.columns(3)
    cols[0].metric("Допуск", reconciliation["tolerance"])
    cols[1].metric("Макс. отклонение", reconciliation["max_deviation"])
    cols[2].metric("Нарушения", reconciliation["violations"])
    if reconciliation["deviations"]:
        st.dataframe(pd.DataFrame([{"Метрика": row.get("name_display") or row["name"], "Отклонение": row["deviation"], "Статус": row.get("status_display") or row["status"]} for row in reconciliation["deviations"]]), width="stretch", hide_index=True)
    if reconciliation["reason"]:
        st.info(reconciliation["reason"])
    st.subheader("Достаточность истории")
    history = context["history"]
    cols = st.columns(4)
    cols[0].metric("Доступно дней", history["available"])
    cols[1].metric("Требуется дней", history["required"])
    cols[2].metric("Дефицит", history["deficit"])
    cols[3].metric("Достаточно", "да" if history["sufficient"] else "нет")
    st.caption(f"Основание: {history['basis']}; минимум недель: {history['min_train_weeks']}; фолдов: {history['n_folds']}.")


def _page_data_quality(payload: dict[str, Any]) -> None:
    st.header("5. Данные и качество")
    _kpi_block(payload)
    context = payload["context"]
    quality = context["data_quality"]
    cols = st.columns(4)
    cols[0].metric("Строк прочитано", quality["read"])
    cols[1].metric("Строк оставлено", quality["kept"])
    cols[2].metric("Строк исключено", quality["excluded"])
    cols[3].metric("Доля выборки", quality["fraction"])
    if quality["sampled"]:
        st.warning(f"{report.ILLUSTRATIVE} Использована выборка сущностей; прогноз нельзя использовать как утверждённый план.")
    st.subheader("Паспорт источника")
    st.dataframe(pd.DataFrame(quality["rows"]), width="stretch", hide_index=True)
    st.subheader("Исключённые строки")
    exclusions = context["exclusions"]
    if exclusions["rows"]:
        st.dataframe(pd.DataFrame(exclusions["rows"]), width="stretch", hide_index=True)
    else:
        st.info("Исключённые строки не зафиксированы.")
    if exclusions.get("info"):
        st.caption(exclusions["info"])
    st.caption(f"Хеш исключённых строк: {quality['excluded_sha256']}")
    st.subheader("Хеши источника")
    st.dataframe(pd.DataFrame(context["hashes"]), width="stretch", hide_index=True)
    st.subheader("Ограничения")
    limitations = dashboard_view.limitation_rows(context.get("limitations") or [])
    st.dataframe(pd.DataFrame(limitations), width="stretch", hide_index=True) if limitations else st.info("Ограничения не зафиксированы.")
    st.subheader("Открытые вопросы")
    questions = dashboard_view.question_rows(context.get("questions") or [])
    st.dataframe(pd.DataFrame(questions), width="stretch", hide_index=True) if questions else st.info("Открытых вопросов нет.")


def _page_manifest(payload: dict[str, Any]) -> None:
    st.header("6. Манифест и хеши")
    _kpi_block(payload)
    context = payload["context"]
    manifest = payload.get("manifest")
    st.subheader("Паспортные хеши")
    st.dataframe(pd.DataFrame(context["hashes"]), width="stretch", hide_index=True)
    st.subheader("Окружение")
    st.dataframe(pd.DataFrame(context["environment"]), width="stretch", hide_index=True)
    st.subheader("Путь к манифесту")
    st.code(str(payload.get("manifest_path") or report.UNVERIFIED))
    if manifest:
        st.download_button("Скачать манифест JSON", data=json.dumps(manifest, ensure_ascii=False, indent=2), file_name=f"{context['run']['run_id']}_manifest.json", mime="application/json")
        st.subheader("Содержимое манифеста")
        with st.expander("Показать JSON", expanded=False):
            st.json(manifest)
    else:
        st.warning("Манифест отсутствует; приёмка не может быть PASS.")
    st.subheader("Артефакты реестра")
    artifacts = payload["children"]["artifacts"]
    st.dataframe(pd.DataFrame(artifacts), width="stretch", hide_index=True) if artifacts else st.info("Артефакты в реестре отсутствуют.")
    st.subheader("Решения человека")
    decisions = payload["children"]["decisions"]
    st.dataframe(pd.DataFrame(decisions), width="stretch", hide_index=True) if decisions else st.info("Решения по запуску не зафиксированы.")


def main() -> None:
    """Точка входа ``streamlit run src/dashboard.py``."""
    st.set_page_config(page_title="ML dashboard", layout="wide")
    _inject_style()
    try:
        config = _load_config(CONFIG_PATH)
        runs = _load_runs(CONFIG_PATH)
    except (ValueError, OSError) as exc:
        st.error(str(exc))
        st.stop()
    available = [str(row["run_id"]) for row in runs]
    fallback = None
    if not available:
        try:
            fallback = report._resolve_run_id(None, config["paths"])
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
    st.sidebar.title("ML dashboard")
    st.sidebar.caption("Понятная панель качества и прогноза")
    if available:
        labels = {}
        for row in runs:
            run_id = str(row.get("run_id") or "")
            if not run_id:
                continue
            labels[dashboard_view.run_option_label(row)] = run_id
        options = list(labels.keys())
        default_id = str(available[0])
        default_index = 0
        for index, option in enumerate(options):
            if labels[option] == default_id:
                default_index = index
                break
        choice = st.sidebar.selectbox("Запуск (run_id)", options, index=default_index)
        selected = labels.get(choice, default_id)
        st.sidebar.caption(f"run_id: {selected}")
    else:
        selected = fallback
        st.sidebar.warning(f"registry.sqlite пуст; выбран latest_model {selected}")
    page = st.sidebar.radio("Страница", PAGES)
    selection = str(selected) if available else None
    try:
        payload = _load_run(CONFIG_PATH, selection)
    except (ValueError, OSError) as exc:
        st.error(str(exc))
        st.stop()
    if page == PAGES[0]:
        _page_runs(payload, runs)
    elif page == PAGES[1]:
        _page_metrics(payload)
    elif page == PAGES[2]:
        try:
            frame = _load_forecast(CONFIG_PATH, str(selected))
        except (ValueError, OSError) as exc:
            st.error(str(exc))
            st.stop()
        _page_forecast(payload, frame, CONFIG_PATH)
    elif page == PAGES[3]:
        _page_audit(payload)
    elif page == PAGES[4]:
        _page_data_quality(payload)
    else:
        _page_manifest(payload)


main()
