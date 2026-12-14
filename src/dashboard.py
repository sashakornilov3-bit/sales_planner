from __future__ import annotations

"""Streamlit-панель ML-запусков: только чтение registry.sqlite и data/."""

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

import storage
from src import dashboard_data, dashboard_view, report

try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover - Plotly входит в runtime-зависимости
    go = None

CONFIG_PATH = "configs/model.yaml"
PAGES = (
    "Реестр запусков",
    "Метрики и фолды",
    "Прогноз 6 недель",
    "Аудит и история",
    "Данные и качество",
    "Манифест и хеши",
)
FORECAST_COLUMNS = ("Клиент", "Номенклатура", "Адрес доставки", "Дата")


@st.cache_data(show_spinner=False)
def _load_config(path: str) -> dict[str, Any]:
    """Читает конфигурацию путей без записи в проект."""
    return storage.load_yaml_config(path, required=("paths",))


@st.cache_data(show_spinner=False)
def _load_runs(path: str) -> list[dict[str, Any]]:
    """Читает реестр запусков в режиме только чтения."""
    config = _load_config(path)
    return dashboard_data.read_runs(config["paths"])


@st.cache_data(show_spinner=False)
def _load_run(path: str, run_id: str | None) -> dict[str, Any]:
    """Возвращает единый контекст дашборда и реестровые записи запуска."""
    context = report.build_dashboard_context(path, run_id=run_id)
    return {
        "context": context,
        "children": {
            "artifacts": context.get("artifacts") or [],
            "metrics": context.get("metrics") or [],
            "decisions": context.get("decisions") or [],
        },
        "manifest": context.get("manifest") or {},
        "manifest_path": context.get("manifest_path") or report.UNVERIFIED,
    }


@st.cache_data(show_spinner=False)
def _load_forecast(path: str, run_id: str) -> pd.DataFrame | None:
    """Читает Parquet-прогноз выбранного запуска."""
    config = _load_config(path)
    forecasts = str(config["paths"].get("forecasts", "data/forecasts"))
    frame = storage.read_parquet(f"{forecasts}/{run_id}/forecast_6w.parquet")
    return frame if isinstance(frame, pd.DataFrame) else None


def _fold_chart(payload: dict[str, Any]) -> Any:
    """Строит WAPE по фолдам из единого контекста дашборда."""
    context = payload.get("context") or {}
    folds = context.get("folds") or []
    labels = []
    lgbm = []
    ets = []
    for row in folds:
        if not isinstance(row, dict):
            continue
        labels.append(f"fold {row.get('fold')}")
        lgbm.append(dashboard_view.number_value(row.get("lgbm_wape")))
        ets.append(dashboard_view.number_value(row.get("ets_wape")))
    if not labels or go is None:
        return None
    figure = go.Figure()
    figure.add_trace(go.Bar(x=labels, y=lgbm, name="LightGBM"))
    figure.add_trace(go.Bar(x=labels, y=ets, name="ETS"))
    figure.update_layout(
        barmode="group",
        title="WAPE по фолдам",
        yaxis_tickformat=".0%",
        template="plotly_white",
        height=360,
        margin={"l": 40, "r": 20, "t": 50, "b": 40},
    )
    return figure


def _coverage_chart(context: dict[str, Any]) -> Any:
    """Строит покрытие 80% по фолдам."""
    rows = context.get("coverage", {}).get("by_fold", [])
    raw = [(row.get("fold"), row.get("raw")) for row in rows if row.get("raw") is not None]
    if not raw or go is None:
        return None
    labels = [f"fold {fold}" for fold, _ in raw]
    figure = go.Figure(go.Bar(x=labels, y=[value for _, value in raw], name="Покрытие"))
    target = context.get("coverage", {}).get("target_raw")
    if target is not None:
        figure.add_hline(y=target, line_dash="dash", line_color="firebrick")
    figure.update_layout(
        title="Покрытие 80% интервала",
        yaxis_tickformat=".0%",
        template="plotly_white",
        height=340,
        margin={"l": 40, "r": 20, "t": 50, "b": 40},
    )
    return figure


def _importance_chart(context: dict[str, Any]) -> Any:
    """Строит горизонтальную диаграмму топ-признаков по важности."""
    rows = context.get("feature_importance", {}).get("rows", [])
    if not rows or go is None:
        return None
    top = list(reversed(rows[:15]))
    figure = go.Figure(
        go.Bar(
            x=[row.get("raw") for row in top],
            y=[row.get("feature") for row in top],
            orientation="h",
            name="Важность",
        )
    )
    figure.update_layout(
        title="Топ признаков LightGBM",
        template="plotly_white",
        height=420,
        margin={"l": 40, "r": 20, "t": 50, "b": 40},
    )
    return figure


def _status_badge(status: str) -> None:
    """Показывает статус встроенным элементом Streamlit."""
    label = dashboard_view.status_label(status)
    if status == "PASS":
        st.success(label)
    elif status == "FAIL":
        st.error(label)
    else:
        st.warning(label)


def _page_runs(payload: dict[str, Any], runs: list[dict[str, Any]]) -> None:
    st.header("1. Реестр запусков и статусы")
    if runs:
        st.dataframe(
            pd.DataFrame(report._run_status_rows(runs)),
            width="stretch",
            hide_index=True,
        )
    else:
        st.warning("registry.sqlite пуст или отсутствует; данные взяты из latest_model.")
    context = payload["context"]
    run = context["run"]
    st.subheader("Выбранный запуск")
    columns = st.columns(4)
    columns[0].metric(
        "Статус запуска",
        str(run.get("launch_status_display") or run.get("launch_status", report.UNVERIFIED)),
    )
    columns[1].metric(
        "Статус прогноза",
        str(run.get("forecast_status_display") or run.get("forecast_status", report.UNVERIFIED)),
    )
    columns[2].metric(
        "Приёмка", dashboard_view.status_label(context["acceptance"]["status"])
    )
    columns[3].metric("Выборка", "иллюстративная" if run.get("sampled") else "полная")
    st.write(
        {
            "run_id": run.get("run_id"),
            "flow_run_id": run.get("flow_run_id"),
            "as_of": run.get("as_of"),
            "metric": f"{run.get('metric_display') or run.get('metric')} ({run.get('metric')})",
            "created_at": run.get("created_at"),
        }
    )
    if run.get("warnings"):
        st.warning("; ".join(str(item) for item in run["warnings"]))
    with st.expander("Артефакты реестра", expanded=False):
        artifacts = payload["children"]["artifacts"]
        if artifacts:
            st.dataframe(pd.DataFrame(artifacts), width="stretch", hide_index=True)
        else:
            st.info("Артефакты в реестре отсутствуют.")
    with st.expander("Решения человека", expanded=False):
        decisions = payload["children"]["decisions"]
        if decisions:
            st.dataframe(pd.DataFrame(decisions), width="stretch", hide_index=True)
        else:
            st.info("Решения по запуску не зафиксированы.")


def _page_metrics(payload: dict[str, Any]) -> None:
    st.header("2. Метрики LightGBM vs ETS, фолды и сегменты")
    context = payload["context"]
    overall = context["overall"]
    rows = [
        {
            "Модель": name,
            "WAPE": values.get("wape_display"),
            "MASE": values.get("mase_display"),
            "MAE": values.get("mae_display"),
            "RMSE": values.get("rmse_display"),
        }
        for name, values in (
            ("LightGBM", overall.get("lightgbm", {})),
            ("ETS", overall.get("ets", {})),
            ("Наивный прогноз", overall.get("naive", {})),
        )
    ]
    st.subheader("Средние метрики")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    _status_badge(context["acceptance"]["status"])
    if context["acceptance"]["reasons"]:
        st.error("; ".join(context["acceptance"]["reasons"]))
    if context["acceptance"]["checks"]:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Проверка": row["name"],
                        "Факт": row["actual"],
                        "Порог": row["target"],
                        "Статус": row.get("status_display") or row["status"],
                    }
                    for row in context["acceptance"]["checks"]
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    st.subheader("Фолды")
    if context["folds"]:
        st.dataframe(pd.DataFrame(context["folds"]), width="stretch", hide_index=True)
        figure = _fold_chart(payload)
        if figure is not None:
            st.plotly_chart(figure, width="stretch")
    else:
        st.info("Метрики фолдов отсутствуют.")
    st.subheader("Сегменты")
    segments = context["segments"]
    if segments["rows"]:
        st.caption(f"Показано {len(segments['rows'])} из {segments['total']} сегментов.")
        st.dataframe(
            pd.DataFrame(segments["rows"]),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Сегментные метрики отсутствуют.")
    st.subheader("Важность признаков")
    importance = context["feature_importance"]
    if importance["rows"]:
        st.caption(
            f"Показано {importance['shown']} из {importance['total']} признаков "
            "по убыванию вклада."
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Признак": row["feature"],
                        "Важность": row["importance"],
                        "Доля": row["share"],
                    }
                    for row in importance["rows"]
                ]
            ),
            width="stretch",
            hide_index=True,
        )
        figure = _importance_chart(context)
        if figure is not None:
            st.plotly_chart(figure, width="stretch")
    else:
        st.info(importance["reason"])
    st.subheader("Покрытие интервалов")
    coverage_context = context.get("coverage") or {}
    coverage_rows = coverage_context.get("by_fold") or []
    if coverage_rows:
        st.caption(
            f"Среднее: {coverage_context.get('overall') or '—'}; "
            f"цель: {coverage_context.get('target') or '—'}."
        )
        st.dataframe(
            pd.DataFrame(coverage_rows), width="stretch", hide_index=True
        )
    coverage = _coverage_chart(context)
    if coverage is not None:
        st.plotly_chart(coverage, width="stretch")
    else:
        st.info("Покрытие 80% не рассчитано.")
    st.subheader("Метрики реестра")
    metric_rows = dashboard_view.registry_metric_rows(context.get("metrics") or [])
    if metric_rows:
        st.dataframe(pd.DataFrame(metric_rows), width="stretch", hide_index=True)
    else:
        st.info("Метрики реестра отсутствуют.")


def _filtered_forecast(frame: pd.DataFrame) -> pd.DataFrame:
    """Применяет фильтры Клиент/Номенклатура/Адрес доставки и период."""
    work = frame.copy()
    filters = st.columns(3)
    for column, container in zip(FORECAST_COLUMNS[:3], filters):
        options = sorted(str(value) for value in work[column].dropna().unique())
        chosen = container.multiselect(column, options, placeholder="Все")
        if chosen:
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


def _page_forecast(payload: dict[str, Any], frame: pd.DataFrame | None) -> None:
    st.header("3. Прогноз 6 недель с интервалами")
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
    metric = st.selectbox(
        "Метрика",
        ("units", "kg", "amount"),
        format_func=lambda value: {"units": "шт", "kg": "кг", "amount": "сумма без НДС"}[value],
    )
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
    by_date = (
        work.groupby("_date", as_index=False)[required].sum().sort_values("_date")
    )
    total = float(work[target].sum())
    st.metric("Суммарный прогноз", f"{total:,.0f}".replace(",", " "))
    y_max = float(by_date[target].max()) if not by_date.empty else 0.0
    upper_max = float(by_date[upper].max()) if not by_date.empty else 0.0
    clip_upper = upper_max > y_max * 4 and y_max > 0
    y_limit = y_max * 1.25 if clip_upper else None
    display_upper = by_date[upper].clip(upper=y_limit) if y_limit else by_date[upper]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=by_date["_date"],
            y=by_date[lower],
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=by_date["_date"],
            y=display_upper,
            fill="tonexty",
            fillcolor="rgba(31, 95, 139, 0.14)",
            line={"width": 0},
            name="80% интервал",
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=by_date["_date"],
            y=by_date[target],
            mode="lines+markers",
            name="Прогноз",
            line={"color": "#1f5f8b", "width": 3, "shape": "spline"},
            marker={"size": 6, "line": {"color": "white", "width": 1}},
            hovertemplate="Прогноз: %{y:,.0f}<extra></extra>",
        )
    )
    title = f"{columns[1]} на 6 недель"
    if clip_upper:
        title += " (верх интервала обрезан по шкале)"
    figure.update_layout(
        title=title,
        template="plotly_white",
        height=440,
        margin={"l": 54, "r": 24, "t": 60, "b": 44},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.5, "xanchor": "center"},
        xaxis={"showgrid": False, "showline": True, "linecolor": "#d9e1e8"},
        yaxis={"tickformat": ",.0f", "rangemode": "tozero", "gridcolor": "#e8eef3", "zeroline": False},
    )
    if y_limit is not None:
        figure.update_yaxes(range=[0, y_limit])
    st.plotly_chart(figure, width="stretch")
    if clip_upper:
        st.caption("Шкала подобрана по прогнозу; верхний край 80% интервала обрезан для читаемости.")
    context = payload.get("context") or {}
    forecast_context = context.get("forecast") or {}
    context_metric = str(context.get("metric") or "units")
    ets_weekly = forecast_context.get("ets_weekly") or []
    if ets_weekly and metric == context_metric:
        weekly = pd.DataFrame(ets_weekly)
        weekly["_week_end"] = pd.to_datetime(weekly["week_end"], errors="coerce")
        weekly["lgbm_value"] = pd.to_numeric(
            weekly.get("lgbm_value"), errors="coerce"
        )
        weekly["ets_value"] = pd.to_numeric(
            weekly.get("ets_value"), errors="coerce"
        )
        weekly["ensemble_value"] = pd.to_numeric(
            weekly.get("ensemble"), errors="coerce"
        ).fillna(weekly["lgbm_value"])
        weekly = weekly.dropna(subset=["_week_end"])
        if not weekly.empty:
            ensemble_on = bool(forecast_context.get("ensemble_enabled"))
            weekly_figure = go.Figure()
            final_values = (
                weekly["ensemble_value"] if ensemble_on else weekly["lgbm_value"]
            )
            weekly_figure.add_trace(
                go.Scatter(
                    x=weekly["_week_end"],
                    y=final_values,
                    mode="lines+markers",
                    name="Итоговый прогноз (ансамбль)" if ensemble_on else "Прогноз",
                    line={"color": "#1f5f8b", "width": 4, "shape": "spline"},
                    marker={"size": 9},
                    fill="tozeroy",
                    fillcolor="rgba(31, 95, 139, 0.10)",
                )
            )
            if ensemble_on:
                weekly_figure.add_trace(
                    go.Scatter(
                        x=weekly["_week_end"],
                        y=weekly["lgbm_value"],
                        mode="lines+markers",
                        name="LightGBM до ансамбля",
                        line={"color": "#6f8495", "width": 2, "dash": "dash"},
                        marker={"size": 6},
                    )
                )
            weekly_figure.add_trace(
                go.Scatter(
                    x=weekly["_week_end"],
                    y=weekly["ets_value"],
                    mode="lines+markers",
                    name="ETS, бенчмарк",
                    line={"color": "#c26b1b", "width": 2, "dash": "dashdot"},
                    marker={"size": 6},
                )
            )
            weekly_figure.update_layout(
                title=(
                    "Недельный прогноз: LightGBM, ETS и ансамбль"
                    if ensemble_on
                    else "Недельное сравнение прогноза и ETS"
                ),
                xaxis_title="Конец недели",
                yaxis_title=target,
                template="plotly_white",
                height=440,
                margin={"l": 50, "r": 24, "t": 60, "b": 44},
                hovermode="x unified",
                yaxis={"gridcolor": "#e8eef3", "zeroline": False},
            )
            st.subheader(
                "Недельный прогноз: LightGBM, ETS и ансамбль"
                if ensemble_on
                else "Недельное сравнение прогноза и ETS"
            )
            st.plotly_chart(weekly_figure, width="stretch")
        columns = ["week", "week_start", "week_end", "lgbm", "ets"]
        renames = {
            "week": "Неделя",
            "week_start": "Начало",
            "week_end": "Конец",
            "lgbm": "LightGBM, сумма",
            "ets": "ETS, прогноз",
        }
        if forecast_context.get("ensemble_enabled"):
            columns.append("ensemble")
            renames.update(
                {"lgbm": "LightGBM до ансамбля", "ensemble": "Итог (ансамбль)"}
            )
        st.subheader("ETS, недельные итоги")
        st.dataframe(
            weekly[columns].rename(columns=renames),
            width="stretch",
            hide_index=True,
        )
        st.caption(f"Сумма ETS за 6 недель: {forecast_context.get('ets_total')}.")
        if forecast_context.get("ensemble_enabled"):
            st.caption(
                f"Вес ETS в ансамбле: {forecast_context.get('ensemble_weight')}."
            )
    elif ets_weekly:
        st.caption(
            "ETS рассчитан для метрики "
            f"{context_metric}; выбранная метрика — {metric}."
        )
    elif forecast_context.get("ets_reason"):
        st.caption(f"ETS: {forecast_context.get('ets_reason')}.")
    st.subheader("Сумма по датам")
    st.dataframe(by_date, width="stretch", hide_index=True)
    with st.expander("Отфильтрованные строки прогноза", expanded=False):
        st.dataframe(work.drop(columns=["_date"]), width="stretch", hide_index=True)


def _page_audit(payload: dict[str, Any]) -> None:
    st.header("4. Аудит утечек и достаточность истории")
    context = payload["context"]
    audit = context["audit"]
    st.subheader("Аудит утечек")
    _status_badge(audit["status"])
    if audit.get("reason"):
        st.info(audit["reason"])
    if audit.get("blocking"):
        st.error(f"Блокирующие проверки: {', '.join(audit['blocking'])}")
    if audit["checks"]:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Проверка": row.get("name_display") or row["name"],
                        "Статус": row.get("status_display") or row["status"],
                    }
                    for row in audit["checks"]
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    st.subheader("Post-hoc признаки")
    post_hoc = context["post_hoc"]
    _status_badge(post_hoc["status"])
    if post_hoc["note"]:
        st.info(post_hoc["note"])
    if post_hoc["rows"]:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Область": row["scope"],
                        "Признак": row["feature"],
                        "Статус": row["status"],
                    }
                    for row in post_hoc["rows"]
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    if post_hoc["errors"]:
        st.error("; ".join(post_hoc["errors"]))
    st.subheader("Согласование иерархии")
    reconciliation = context["reconciliation"]
    _status_badge(reconciliation["status"])
    columns = st.columns(3)
    columns[0].metric("Допуск", reconciliation["tolerance"])
    columns[1].metric("Макс. отклонение", reconciliation["max_deviation"])
    columns[2].metric("Нарушения", reconciliation["violations"])
    if reconciliation["deviations"]:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Метрика": row.get("name_display") or row["name"],
                        "Отклонение": row["deviation"],
                        "Статус": row.get("status_display") or row["status"],
                    }
                    for row in reconciliation["deviations"]
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    if reconciliation["reason"]:
        st.info(reconciliation["reason"])
    st.subheader("Достаточность истории")
    history = context["history"]
    columns = st.columns(4)
    columns[0].metric("Доступно дней", history["available"])
    columns[1].metric("Требуется дней", history["required"])
    columns[2].metric("Дефицит", history["deficit"])
    columns[3].metric("Достаточно", "да" if history["sufficient"] else "нет")
    st.caption(
        f"Основание: {history['basis']}; минимум недель: {history['min_train_weeks']}; "
        f"фолдов: {history['n_folds']}."
    )


def _page_data_quality(payload: dict[str, Any]) -> None:
    st.header("5. Данные и качество")
    context = payload["context"]
    quality = context["data_quality"]
    columns = st.columns(4)
    columns[0].metric("Строк прочитано", quality["read"])
    columns[1].metric("Строк оставлено", quality["kept"])
    columns[2].metric("Строк исключено", quality["excluded"])
    columns[3].metric("Доля выборки", quality["fraction"])
    if quality["sampled"]:
        st.warning(
            f"{report.ILLUSTRATIVE} Использована выборка сущностей; "
            "прогноз нельзя использовать как утверждённый план."
        )
    st.subheader("Паспорт источника")
    st.dataframe(
        pd.DataFrame(quality["rows"]),
        width="stretch",
        hide_index=True,
    )
    st.subheader("Исключённые строки")
    exclusions = context["exclusions"]
    if exclusions["rows"]:
        st.dataframe(
            pd.DataFrame(exclusions["rows"]),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Исключённые строки не зафиксированы.")
    if exclusions.get("info"):
        st.caption(exclusions["info"])
    st.caption(f"Хеш исключённых строк: {quality['excluded_sha256']}")
    st.subheader("Хеши источника")
    st.dataframe(
        pd.DataFrame(context["hashes"]),
        width="stretch",
        hide_index=True,
    )
    st.subheader("Ограничения")
    limitations = dashboard_view.limitation_rows(context.get("limitations") or [])
    if limitations:
        st.dataframe(pd.DataFrame(limitations), width="stretch", hide_index=True)
    else:
        st.info("Ограничения не зафиксированы.")
    st.subheader("Открытые вопросы")
    questions = dashboard_view.question_rows(context.get("questions") or [])
    if questions:
        st.dataframe(pd.DataFrame(questions), width="stretch", hide_index=True)
    else:
        st.info("Открытых вопросов нет.")


def _page_manifest(payload: dict[str, Any]) -> None:
    st.header("6. Манифест и хеши (фиксация)")
    context = payload["context"]
    manifest = payload.get("manifest")
    st.subheader("Паспортные хеши")
    st.dataframe(
        pd.DataFrame(context["hashes"]),
        width="stretch",
        hide_index=True,
    )
    st.subheader("Окружение")
    st.dataframe(
        pd.DataFrame(context["environment"]),
        width="stretch",
        hide_index=True,
    )
    st.subheader("Путь к манифесту")
    st.code(str(payload.get("manifest_path") or report.UNVERIFIED))
    st.subheader("Манифест")
    st.caption(payload.get("manifest_path", report.UNVERIFIED))
    if manifest:
        st.download_button(
            "Скачать манифест JSON",
            data=json.dumps(manifest, ensure_ascii=False, indent=2),
            file_name=f"{context['run']['run_id']}_manifest.json",
            mime="application/json",
        )
        st.subheader("Содержимое манифеста")
        with st.expander("Показать JSON", expanded=False):
            st.json(manifest)
    else:
        st.warning("Манифест отсутствует; приёмка не может быть PASS.")
    st.subheader("Артефакты реестра")
    artifacts = payload["children"]["artifacts"]
    if artifacts:
        st.dataframe(pd.DataFrame(artifacts), width="stretch", hide_index=True)
    else:
        st.info("Артефакты в реестре отсутствуют.")
    st.subheader("Решения человека")
    decisions = payload["children"]["decisions"]
    if decisions:
        st.dataframe(pd.DataFrame(decisions), width="stretch", hide_index=True)
    else:
        st.info("Решения по запуску не зафиксированы.")


def main() -> None:
    """Точка входа ``streamlit run src/dashboard.py``."""
    st.set_page_config(page_title="ML dashboard", layout="wide")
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
        _page_forecast(payload, frame)
    elif page == PAGES[3]:
        _page_audit(payload)
    elif page == PAGES[4]:
        _page_data_quality(payload)
    else:
        _page_manifest(payload)


main()
