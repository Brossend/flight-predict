# Материалы для шести слайдов

| Слайд | Тезис | График или скриншот |
| --- | --- | --- |
| 1. Задача и охват | Риск задержки прибытия ≥15 минут по плановым полям. BTS, США, 2023–2024 | [Обзор дашборда](../fp-009/screenshots/01-overview.png) |
| 2. Хранение и Spark | Слои Bronze, Silver и Gold. В контролируемом сравнении CSV и Parquet берутся одинаковые поля | [Объёмы](../fp-004/figures/01-storage.png) · [Форматы](../fp-004/figures/02-csv-parquet.png) |
| 3. Данные и признаки | Временные train, validation и test. 110 признаков, отраслевые категории и импутация на train | [Границы выборок](../fp-005/figures/01-split-sizes.png) · [Баланс классов](../fp-005/figures/02-class-balance.png) |
| 4. Выбор и качество модели | Сравнение на validation, зафиксированный порог 0,225 и независимая оценка test | [PR на validation](../fp-007/figures/02-pr-curves.png) · [Матрица test](../fp-007/figures/04-test-confusion-matrix.png) |
| 5. Демонстрация прогноза | Единичный сценарий, импутация и неизвестные категории, пакетный CSV | [Прогноз](../fp-009/screenshots/05-prediction-result.png) · [Предупреждения](../fp-009/screenshots/06-prediction-warning.png) · [CSV](../fp-009/screenshots/07-batch-prediction.png) |
| 6. Воспроизводимость | DAG, проверенные пропуски, восстановление принятого релиза. Облачная проверка ожидает доступа | [DAG и статусы](../fp-009/screenshots/08-pipeline.png) · [Мониторинг](../fp-009/screenshots/09-monitoring.png) |

Под каждым рисунком укажите выборку или период. Для FP-007 validation и test показывайте их отдельно. Числа и исходные артефакты собраны в [сводке проекта](project_summary.md).
