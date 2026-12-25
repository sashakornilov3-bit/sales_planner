from __future__ import annotations

"""Точка входа CLI планировщика продаж."""

import argparse
import sys
import webbrowser
from pathlib import Path
from typing import Any, Callable

from storage import load_config, resolve_writable
from workflow import (
    Result,
    run_baseline,
    run_dashboard,
    run_disaggregate,
    run_export,
    run_forecast,
    run_ingest,
    run_ml_audit,
    run_ml_bias_report,
    run_ml_ets,
    run_ml_evaluate,
    run_ml_export,
    run_ml_features,
    run_ml_metric_choice,
    run_ml_monthly_backtest,
    run_ml_predict,
    run_ml_sufficiency,
    run_ml_returns,
    run_ml_train,
    run_season,
    run_validate,
)


def build_parser(config: dict[str, Any] | None = None) -> argparse.ArgumentParser:
    """Собирает парсер подкоманд планировщика."""
    settings = config or load_config()
    defaults = settings["defaults"]
    parser = argparse.ArgumentParser(
        prog="planner.py",
        description="Планирование продаж: базовая линия и горизонт 6 недель",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="прочитать факт из CSV/XLSX")
    ingest.add_argument("--input", help="путь к входному файлу")
    ingest.add_argument("--sheet", help="имя или номер листа XLSX (1 = первый)")
    ingest.set_defaults(handler=handle_ingest)

    base = commands.add_parser("baseline", help="построить базовую линию")
    base.add_argument("--weeks", type=int, default=defaults["weeks"])
    base.add_argument("--exclude-promo", action="store_true")
    base.add_argument("--metric", choices=("units", "amount"), default=defaults["metric"])
    base.set_defaults(handler=handle_baseline)

    season = commands.add_parser("season", help="рассчитать сезонные индексы")
    season.add_argument("--method", default=defaults["method"])
    season.add_argument("--period", default=defaults["period"])
    season.set_defaults(handler=handle_season)

    forecast = commands.add_parser("forecast", help="построить версию плана")
    forecast.add_argument("--horizon", default=defaults["horizon"])
    forecast.add_argument("--level", default=defaults["level"])
    forecast.add_argument("--version")
    forecast.set_defaults(handler=handle_forecast)

    split = commands.add_parser("disaggregate", help="разбить 6 недель на 3")
    split.add_argument("--from", dest="from_horizon", default=defaults["from_horizon"])
    split.add_argument("--to", dest="to_horizon", default=defaults["to_horizon"])
    split.add_argument("--method", default=defaults["disaggregate_method"])
    split.set_defaults(handler=handle_disaggregate)

    validate = commands.add_parser("validate", help="проверить качество данных")
    validate.add_argument("--check", default=defaults["checks"])
    validate.add_argument("--metric", choices=("units", "amount"), default=defaults["metric"])
    validate.set_defaults(handler=handle_validate)

    ml_features = commands.add_parser("ml-features", help="построить ML-признаки")
    ml_features.add_argument("--input", help="CSV, XLSX или Parquet")
    ml_features.add_argument("--as-of", help="дата среза YYYY-MM-DD")
    ml_features.add_argument("--metric", choices=("units", "kg", "amount"))
    ml_features.add_argument("--config", default="configs/model_hierarchical.yaml")
    ml_features.set_defaults(handler=handle_ml_features)

    ml_suff = commands.add_parser("ml-sufficiency", help="проверить достаточность истории для ML/ETS")
    ml_suff.add_argument("--input", help="CSV, XLSX или Parquet")
    ml_suff.add_argument("--config", default="configs/model_hierarchical.yaml")
    ml_suff.set_defaults(handler=handle_ml_sufficiency)

    ml_returns = commands.add_parser("ml-returns", help="выбрать класс модели возвратов по MASE/MAE")
    ml_returns.add_argument("--cleaned-fact", default="data/cleaned_fact.parquet")
    ml_returns.add_argument("--excluded-rows", default="data/excluded_rows.parquet")
    ml_returns.add_argument("--posthoc-report")
    ml_returns.set_defaults(handler=handle_ml_returns)

    ml_train = commands.add_parser("ml-train", help="обучить ML-модель")
    ml_train.add_argument("--config", default="configs/model_hierarchical.yaml")
    ml_train.add_argument("--input", help="CSV, XLSX или Parquet")
    ml_train.add_argument("--as-of", help="дата среза YYYY-MM-DD")
    ml_train.add_argument("--seed", type=int, default=42)
    ml_train.add_argument("--metric", choices=("units", "kg", "amount"))
    ml_train.set_defaults(handler=handle_ml_train)

    ml_ets = commands.add_parser("ml-ets", help="рассчитать ETS-бенчмарк")
    ml_ets.add_argument("--run-id")
    ml_ets.add_argument("--input", help="CSV, XLSX или Parquet")
    ml_ets.add_argument("--config", default="configs/model_hierarchical.yaml")
    ml_ets.set_defaults(handler=handle_ml_ets)

    ml_evaluate = commands.add_parser("ml-evaluate", help="оценить модель на rolling-origin")
    ml_evaluate.add_argument("--run-id")
    ml_evaluate.add_argument("--segments", help="client,category,region")
    ml_evaluate.add_argument("--config", default="configs/model_hierarchical.yaml")
    ml_evaluate.set_defaults(handler=handle_ml_evaluate)

    ml_bias = commands.add_parser(
        "ml-bias",
        help="оценить смещение прогноза относительно факта после среза",
    )
    ml_bias.add_argument("--run-id")
    ml_bias.add_argument("--horizon", default="6w")
    ml_bias.add_argument("--segments", help="client,category,region")
    ml_bias.add_argument("--config", default="configs/model_hierarchical.yaml")
    ml_bias.set_defaults(handler=handle_ml_bias)

    ml_monthly = commands.add_parser(
        "ml-monthly-backtest",
        help="оценить месячный KPI портфеля (mean-of-fold и pooled)",
    )
    ml_monthly.add_argument("--run-id")
    ml_monthly.add_argument("--config", default="configs/model_monthly.yaml")
    ml_monthly.add_argument("--threshold", type=float, default=0.05)
    ml_monthly.set_defaults(handler=handle_ml_monthly_backtest)

    ml_metric = commands.add_parser(
        "ml-metric-choice", help="сравнить WAPE шт и кг по двум запускам"
    )
    ml_metric.add_argument("--run-id", required=True, help="оценённый запуск metric=units")
    ml_metric.add_argument("--kg-run-id", required=True, help="оценённый запуск metric=kg")
    ml_metric.add_argument("--config", default="configs/model.yaml")
    ml_metric.set_defaults(handler=handle_ml_metric_choice)

    ml_predict = commands.add_parser("ml-predict", help="построить ML-прогноз")
    ml_predict.add_argument("--run-id", required=True)
    ml_predict.add_argument("--horizon", default="6w")
    ml_predict.add_argument("--level", help="sku,client,delivery_point")
    ml_predict.add_argument("--input", help="CSV, XLSX или Parquet")
    ml_predict.add_argument("--as-of", help="дата среза YYYY-MM-DD")
    ml_predict.add_argument("--config", default="configs/model_hierarchical.yaml")
    ml_predict.set_defaults(handler=handle_ml_predict)

    ml_audit = commands.add_parser("ml-audit", help="проверить утечки ML-модели")
    ml_audit.add_argument("--run-id")
    ml_audit.add_argument("--check", help="point-in-time,group-overlap,post-hoc")
    ml_audit.add_argument("--config", default="configs/model_hierarchical.yaml")
    ml_audit.set_defaults(handler=handle_ml_audit)

    ml_export = commands.add_parser("ml-export", help="экспортировать обучение и прогноз в Excel")
    ml_export.add_argument("--run-id")
    ml_export.add_argument("--horizon", default=defaults["ml_horizon"])
    ml_export.add_argument("--output", default=defaults.get("ml_output") or None)
    ml_export.add_argument("--max-rows", type=int)
    ml_export.add_argument("--config", default="configs/model_hierarchical.yaml")
    ml_export.set_defaults(handler=handle_ml_export)

    dashboard = commands.add_parser(
        "dashboard", help="найти запуск и открыть ML-дашборд"
    )
    dashboard.add_argument("--run-id", help="явный зарегистрированный run_id")
    dashboard.add_argument("--output-dir", help="каталог HTML-снимка")
    dashboard.add_argument(
        "--open", action="store_true", help="открыть HTML в браузере"
    )
    dashboard.add_argument("--config", default="configs/model.yaml")
    dashboard.set_defaults(handler=handle_dashboard)

    export = commands.add_parser("export", help="экспортировать версию плана")
    export.add_argument("--format", default=defaults["export_format"])
    export.add_argument("--version", required=True)
    export.set_defaults(handler=handle_export)

    gui_command = commands.add_parser("gui", help="открыть графический интерфейс")
    gui_command.set_defaults(handler=handle_gui)
    return parser


def print_table(title: str, rows: list[dict[str, Any]]) -> None:
    """Печатает простую таблицу в stdout без внешних библиотек."""
    print(title)
    if not rows:
        print("(пусто)")
        return
    columns = list(rows[0].keys())
    widths = {name: max(len(name), *(len(str(row.get(name, ""))) for row in rows)) for name in columns}
    print(" | ".join(name.ljust(widths[name]) for name in columns))
    print("-+-".join("-" * widths[name] for name in columns))
    for row in rows:
        print(" | ".join(str(row.get(name, "")).ljust(widths[name]) for name in columns))


def print_result(result: Result) -> None:
    """Печатает результат оркестратора в едином формате."""
    print_table(result["title"], result["rows"])
    for note in result.get("notes", []):
        print(note)
    for warning in result.get("warnings", []):
        print(f"ПРЕДУПРЕЖДЕНИЕ: {warning}")


def handle_ingest(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Читает входной файл и сохраняет нормализованный факт в JSON."""
    print_result(run_ingest(config, args.input, args.sheet))


def handle_baseline(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Строит и сохраняет базовую линию."""
    print_result(run_baseline(config, args.weeks, args.exclude_promo, args.metric))


def handle_season(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Рассчитывает сезонные индексы и сохраняет их в JSON."""
    print_result(run_season(config, args.method, args.period))


def handle_forecast(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Строит версию прогноза и сохраняет её локально."""
    print_result(run_forecast(config, args.horizon, args.level, args.version))


def handle_disaggregate(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Дезагрегирует прогноз и печатает суммы по интервалам."""
    print_result(run_disaggregate(config, args.from_horizon, args.to_horizon, args.method))


def handle_validate(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Проверяет данные и пишет JSON-отчёт валидации."""
    print_result(run_validate(config, args.check, args.metric))


def handle_export(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Экспортирует выбранную версию плана в XLSX."""
    print_result(run_export(config, args.version, args.format))


def handle_ml_features(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Строит point-in-time признаки и сохраняет Parquet."""
    del config
    print_result(
        run_ml_features(
            config_path=args.config,
            input_path=args.input,
            as_of=args.as_of,
            metric=args.metric,
        )
    )


def handle_ml_sufficiency(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Проверяет достаточность истории и пишет артефакты sufficiency."""
    print_result(
        run_ml_sufficiency(
            config,
            input_path=args.input,
            config_path=args.config,
        )
    )

def handle_ml_returns(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Выбирает класс модели возвратов по MASE/MAE."""
    print_result(
        run_ml_returns(
            config,
            cleaned_fact_path=args.cleaned_fact,
            excluded_rows_path=args.excluded_rows,
            posthoc_report_path=args.posthoc_report,
        )
    )


def handle_ml_train(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Обучает LightGBM и сохраняет артефакты run."""
    del config
    print_result(
        run_ml_train(
            config_path=args.config,
            seed=args.seed,
            input_path=args.input,
            metric=args.metric,
            as_of=args.as_of,
        )
    )


def handle_ml_ets(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Считает ETS-бенчмарк и обновляет реестр."""
    del config
    print_result(
        run_ml_ets(
            config_path=args.config,
            run_id=args.run_id,
            input_path=args.input,
        )
    )


def handle_ml_evaluate(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Оценивает fold-прогнозы и сохраняет отчёт."""
    del config
    print_result(
        run_ml_evaluate(
            config_path=args.config,
            run_id=args.run_id,
            segments=args.segments,
        )
    )


def handle_ml_bias(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Считает смещение прогноза относительно факта после среза."""
    del config
    print_result(
        run_ml_bias_report(
            config_path=args.config,
            run_id=args.run_id,
            horizon=args.horizon,
            segments=args.segments,
        )
    )


def handle_ml_metric_choice(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Фиксирует сравнение WAPE шт и кг по двум оценённым запускам."""
    del config
    print_result(
        run_ml_metric_choice(
            units_run_id=args.run_id,
            kg_run_id=args.kg_run_id,
            config_path=args.config,
        )
    )


def handle_ml_monthly_backtest(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Оценивает monthly KPI портфеля по сохранённым fold-прогнозам."""
    del config
    print_result(
        run_ml_monthly_backtest(
            config_path=args.config,
            run_id=args.run_id,
            threshold=args.threshold,
        )
    )


def handle_ml_predict(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Строит рекурсивный прогноз и сохраняет Parquet."""
    del config
    print_result(
        run_ml_predict(
            config_path=args.config,
            run_id=args.run_id,
            horizon=args.horizon,
            level=args.level,
            input_path=args.input,
            as_of=args.as_of,
        )
    )


def handle_ml_audit(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Проверяет point-in-time и пересечения."""
    del config
    print_result(
        run_ml_audit(
            config_path=args.config,
            run_id=args.run_id,
            checks=args.check,
        )
    )


def handle_ml_export(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Экспортирует артефакты ML и прогноз в Excel."""
    del config
    print_result(
        run_ml_export(
            config_path=args.config,
            run_id=args.run_id,
            output=args.output,
            horizon=args.horizon,
            max_rows=args.max_rows,
        )
    )


def handle_dashboard(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Находит запуск, строит HTML-дашборд и при необходимости открывает его."""
    del config
    result = run_dashboard(
        config_path=args.config,
        run_id=args.run_id,
        output_dir=args.output_dir,
    )
    print_result(result)
    if not args.open:
        return
    html = str(result.get("html") or "")
    if not html:
        raise ValueError("Дашборд не создан: пустой путь к HTML")
    path = Path(html)
    if not path.is_absolute():
        path = resolve_writable(html)
    try:
        opened = webbrowser.open(path.resolve().as_uri())
    except OSError as exc:
        raise ValueError(f"Не удалось открыть браузер: {exc}") from exc
    if not opened:
        print(f"HTML сохранён: {path}")


def handle_gui(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Открывает Tkinter-интерфейс, импортируя его только по запросу."""
    del args
    try:
        import tkinter as tk

        from gui import launch
    except ImportError as exc:
        raise ValueError(f"Tkinter недоступен: {exc}") from exc
    try:
        launch(config)
    except tk.TclError as exc:
        raise ValueError(f"Не удалось открыть GUI: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    """Запускает CLI; возвращает код завершения 0, 1 или 2."""
    config = load_config()
    parser = build_parser(config)
    args = parser.parse_args(argv)
    try:
        handler: Callable[[argparse.Namespace, dict[str, Any]], None] = args.handler
        handler(args, config)
    except (ValueError, OSError, KeyError) as exc:
        print(f"Ошибка данных: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        module = type(exc).__module__
        if module.startswith(("lightgbm", "pyarrow")):
            print(f"Ошибка данных: {exc}", file=sys.stderr)
            return 1
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
