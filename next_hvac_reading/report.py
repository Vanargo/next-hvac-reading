"""Summarize paired results and produce a human-readable report.

Metrics and thresholds: docs/experiment-protocol.md, Decision rule.
"""

import math
from collections import Counter

from .data import CLASSES, EXTRA, SEASONS

METHODS = ("baseline", "fixed", "adaptive")
PRIMARY_TARGET = 0.05
ALLOWED_DROP = -0.05
SEASON_NAMES = dict(zip(SEASONS, ("Осень 2020", "Весна 2021", "Лето 2021", "Зима 2022"), strict=True))
CLASS_NAMES = dict(zip(CLASSES, (
    "Штатная работа", "Настройка охлаждения наружным воздухом", "Заслонка",
    "Регулирование приточного воздуха",
), strict=True))
CHANNEL_NAMES = dict(zip(EXTRA, ("Температура смеси", "Расход притока", "Мощность"), strict=True))


def accuracy(rows, predicted):
    total = math.fsum(row["weight"] for row in rows)
    return math.fsum(row["weight"] for row in rows if predicted(row) == row["class"]) / total


def slice_metrics(rows):
    rates = {name: accuracy(rows, lambda row: row[f"{name}_class"]) for name in METHODS}
    return {
        "intervals": len(rows),
        "days": len({(row["source"], row["day"]) for row in rows}),
        "accuracy": rates,
        "difference": rates["adaptive"] - rates["fixed"],
    }


def decision(total, seasonal):
    # The tolerance applies to decimal boundaries after floating-point summation.
    eps = 1e-14
    conditions = {
        "overall_at_least_five_points": total >= PRIMARY_TARGET - eps,
        "positive_in_at_least_three_seasons": sum(value > eps for value in seasonal) >= 3,
        "no_drop_over_five_points": min(seasonal) >= ALLOWED_DROP - eps,
    }
    if all(conditions.values()):
        verdict = "practical_support"
    elif total <= eps:
        verdict = "negative"
    else:
        verdict = "inconclusive"
    return {"verdict": verdict, "conditions": conditions}


def transitions(rows, method):
    pairs = [(r["baseline_class"] == r["class"], r[f"{method}_class"] == r["class"]) for r in rows]
    return {"corrected": pairs.count((False, True)), "spoiled": pairs.count((True, False))}


def confusion(rows, method):
    counts = Counter((row["class"], row[f"{method}_class"]) for row in rows)
    return {actual: {prediction: counts[actual, prediction] for prediction in CLASSES} for actual in CLASSES}


def summarize(rows, folds):
    by_season = {}
    references = {}
    for fold in folds:
        season = fold["season"]
        members = [row for row in rows if row["season"] == season]
        by_season[season] = dict(
            slice_metrics(members),
            fixed_channel=fold["fixed_channel"],
            by_class={label: slice_metrics([row for row in members if row["class"] == label]) for label in CLASSES},
            confusion={method: confusion(members, method) for method in METHODS},
            transitions={method: transitions(members, method) for method in ("fixed", "adaptive")},
            adaptive_channels={channel: sum(row["adaptive_channel"] == channel for row in members) for channel in EXTRA},
        )
        references[season] = {
            channel: accuracy(members, lambda row: row["reference_classes"][channel]) for channel in EXTRA
        }

    overall = dict(
        slice_metrics(rows),
        seasons=len(folds), units=1,
        by_class={label: slice_metrics([row for row in rows if row["class"] == label]) for label in CLASSES},
        confusion={method: confusion(rows, method) for method in METHODS},
        transitions={method: transitions(rows, method) for method in ("fixed", "adaptive")},
        adaptive_channels={channel: sum(row["adaptive_channel"] == channel for row in rows) for channel in EXTRA},
        discordant_diagnoses=sum(row["adaptive_class"] != row["fixed_class"] for row in rows),
        different_channels=sum(row["adaptive_channel"] != row["fixed_channel"] for row in rows),
    )
    differences = {season: by_season[season]["difference"] for season in SEASONS}
    levels = sorted({(row["class"], row["level"]) for row in rows if row["level"]})
    return {
        "overall": overall,
        "by_season": by_season,
        "fixed_references": references,
        "by_scenario_level": {
            f"{label}:{level}": slice_metrics([row for row in rows if row["class"] == label and row["level"] == level])
            for label, level in levels
        },
        "by_temperature_gap": {
            group: slice_metrics([row for row in rows if row["gap_group"] == group])
            for group in sorted({row["gap_group"] for row in rows})
        },
        "robustness": {
            "seasonal_range": [min(differences.values()), max(differences.values())],
            "mean_omitting_each_season": {
                season: math.fsum(value for key, value in differences.items() if key != season) / 3
                for season in SEASONS
            },
        },
        "decision": decision(overall["difference"], list(differences.values())),
    }


def format_table_line(name, result):
    scores = [f'{100 * result["accuracy"][name]:.2f} %' for name in METHODS]
    return f'| {name} | {result["intervals"]} | {result["days"]} | ' + " | ".join(scores) + f' | {100 * result["difference"]:+.2f} |'


def markdown(summary, settings):
    comparison = summary["primary"]
    sensitivity = summary["sensitivity"]
    overall = comparison["overall"]
    verdicts = {
        "practical_support": "Сравнение дало практическую поддержку гипотезе.",
        "negative": "По основному показателю выбор для конкретного случая не дал выигрыша.",
        "inconclusive": "Выигрыш положительный, однако выполнены не все условия поддержки гипотезы.",
    }
    labels = {
        "overall_at_least_five_points": "Общий выигрыш не менее 5 процентных пунктов",
        "positive_in_at_least_three_seasons": "Выигрыш хотя бы в трёх сезонах",
        "no_drop_over_five_points": "Ухудшение ни в одном сезоне не превышает 5 пунктов",
    }
    header = [
        "| Срез | Интервалы | Дни | Без запроса | Фиксированный | Выбор по случаю | Разница, п. п. |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    text = [
        "# Результат сравнения на данных Oak Ridge", "",
        verdicts[comparison["decision"]["verdict"]],
        f'Выбор по случаю дал **{100 * overall["accuracy"]["adaptive"]:.2f} %** верных диагнозов, '
        f'фиксированный канал дал **{100 * overall["accuracy"]["fixed"]:.2f} %**. '
        f'Разница составила **{100 * overall["difference"]:+.2f} процентного пункта**.', "",
        f'Проверка охватывает {overall["intervals"]} получасовых интервалов, {overall["days"]} дней, '
        f'{overall["seasons"]} сезона и одну лабораторную установку. Сезоны, классы внутри сезона '
        'и дни внутри класса получили равный вклад. Оба способа использовали по одному дополнительному каналу.',
        "", "## Итоги по сезонам", "", *header, format_table_line("Все сезоны", overall),
    ]
    for season in SEASONS:
        text.append(format_table_line(SEASON_NAMES[season], comparison["by_season"][season]))
    text.extend(["", "## Условия поддержки гипотезы", ""])
    for key, satisfied in comparison["decision"]["conditions"].items():
        text.append(f'- {labels[key]} — {"выполнено" if satisfied else "не выполнено"}.')
    text.extend(["", "## Выбранные каналы и изменения диагнозов", "",
                 "| Сезон | Фиксированный канал | Смесь | Расход | Мощность | Исправлено, выбор по случаю | Испорчено, выбор по случаю |",
                 "|---|---|---:|---:|---:|---:|---:|"])
    for season in SEASONS:
        row = comparison["by_season"][season]
        counts = " | ".join(str(row["adaptive_channels"][channel]) for channel in EXTRA)
        transition = row["transitions"]["adaptive"]
        text.append(
            f'| {SEASON_NAMES[season]} | {CHANNEL_NAMES[row["fixed_channel"]]} | {counts} | '
            f'{transition["corrected"]} | {transition["spoiled"]} |'
        )
    fixed = overall["transitions"]["fixed"]
    adaptive = overall["transitions"]["adaptive"]
    text.extend([
        "", f'Относительно диагноза без запроса выбор по случаю исправил {adaptive["corrected"]} '
        f'и испортил {adaptive["spoiled"]} диагнозов. Фиксированный канал исправил {fixed["corrected"]} '
        f'и испортил {fixed["spoiled"]}. Способы запросили разные каналы на {overall["different_channels"]} '
        f'интервалах и выдали разные диагнозы на {overall["discordant_diagnoses"]} интервалах.',
        "", "## Итоги по классам", "", *header,
    ])
    for label in CLASSES:
        text.append(format_table_line(CLASS_NAMES[label], overall["by_class"][label]))
    text.extend(["", "## Ошибки по классам и сезонам", "",
                 "| Сезон | Класс | Без запроса | Фиксированный | Выбор по случаю |",
                 "|---|---|---:|---:|---:|"])
    for season in SEASONS:
        matrices = comparison["by_season"][season]["confusion"]
        for label in CLASSES:
            counts = [
                sum(count for predicted, count in matrices[method][label].items() if predicted != label)
                for method in METHODS
            ]
            text.append(f'| {SEASON_NAMES[season]} | {CLASS_NAMES[label]} | {counts[0]} | {counts[1]} | {counts[2]} |')
    text.extend(["", "## Справочное сравнение отдельных каналов", "",
                 "| Сезон | Температура смеси | Расход притока | Мощность |",
                 "|---|---:|---:|---:|"])
    for season in SEASONS:
        scores = [f'{100 * comparison["fixed_references"][season][channel]:.2f} %' for channel in EXTRA]
        text.append(f'| {SEASON_NAMES[season]} | ' + " | ".join(scores) + " |")
    text.extend(["", "Основной фиксированный канал для каждого сезона выбран по остальным сезонам.",
                 "", "## Срезы по условиям опыта", "", *header])
    for key, result in comparison["by_scenario_level"].items():
        label, level = key.split(":")
        text.append(format_table_line(f"{CLASS_NAMES[label]}, уровень {level}", result))
    for group, result in comparison["by_temperature_gap"].items():
        label = "Перепад выше медианы" if group == "above_median" else "Перепад не выше медианы"
        text.append(format_table_line(label, result))
    low, high = (100 * value for value in comparison["robustness"]["seasonal_range"])
    text.extend(["", "## Устойчивость результата", "",
                 f"Разницы по четырём сезонам лежат в диапазоне от {low:+.2f} до {high:+.2f} п. п.",
                 "", "| Исключённый сезон | Средняя разница по трём остальным, п. п. |", "|---|---:|"])
    for season in SEASONS:
        value = comparison["robustness"]["mean_omitting_each_season"][season]
        text.append(f"| {SEASON_NAMES[season]} | {100 * value:+.2f} |")
    text.extend([
        "", f'После включения подозрительного интервала число интервалов составило '
        f'{sensitivity["overall"]["intervals"]}, а разница составила '
        f'{100 * sensitivity["overall"]["difference"]:+.2f} п. п. '
        f'{verdicts[sensitivity["decision"]["verdict"]]}', "",
        "Все опыты относятся к одной установке. Эти результаты описывают её записанные режимы. "
        "Сравнение использует интервалы, где архив содержит все три возможных дополнительных показания.",
        "", "## Воспроизведение", "",
        f'- Версия программы — {settings["program_version"]}, версия протокола — {settings["protocol_version"]}.',
        f'- Python — {settings["python"]}, scikit-learn — {settings["dependencies"]["scikit-learn"]}.',
        f'- Контрольная сумма архива SHA-256 — `{settings["archive_sha256"]}`.',
        '- Источники и команды запуска описаны в паспорте данных и инструкции проекта.',
        "",
    ])
    return "\n".join(text)
