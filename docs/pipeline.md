# Автоматизация конвейера

## Назначение оркестратора

Оркестратор объединяет вычислительные модули FlightPredict (`ingestion`, `eda`, `etl`, `gold`, `train`, `evaluate`, `release`, `inference`) в воспроизводимый ML-конвейер без дублирования прикладной логики и без подключения внешних оркестраторов. Итоговая модель Logistic Regression v1 (`fp007-v1` в машинных манифестах, порог 0,225, правило `score > threshold` и отпечаток `a387bd80781624c5835b817a0538f5ff8a1db5d821aa008b64ebc187e2c67b1c`), а также её тестовые метрики (`ROC-AUC = 0,646630`, `PR-AUC = 0,311794`, `F1 = 0,371949`, `Brier = 0,150992`, `ECE = 0,010970`) остаются неизменными.

## Архитектура

Модули оркестратора расположены в пакете `src/flight_predict/`.

- [`pipeline_config.py`](../src/flight_predict/pipeline_config.py) считывает [`configs/pipeline.json`](../configs/pipeline.json), подключает [`configs/training.json`](../configs/training.json) и [`configs/trusted-release.json`](../configs/trusted-release.json) и вычисляет канонический SHA-256 (`config_fingerprint`).
- [`pipeline_state.py`](../src/flight_predict/pipeline_state.py) атомарно ведёт журналы запусков в `artifacts/pipeline/runs/<run_id>/` и `latest_run.json` со статусами `PENDING`, `RUNNING`, `SUCCESS`, `SKIPPED`, `FAILED` и `BLOCKED`.
- [`pipeline_artifacts.py`](../src/flight_predict/pipeline_artifacts.py) выполняет криптографическую проверку слоёв Bronze, EDA, Silver, Gold, препроцессора, моделей, отчётов валидации и отчёта о проверке целостности `test_report_integrity.json`.
- [`pipeline_monitoring.py`](../src/flight_predict/pipeline_monitoring.py) оценивает качество данных Gold и распределение оценок риска с инженерными пороговыми предупреждениями.
- [`pipeline_runner.py`](../src/flight_predict/pipeline_runner.py) проверяет ресурсы (не менее 15 ГиБ свободного места на физическом диске и не менее 896 МиБ доступной памяти WSL) и запускает тяжёлые задачи в изолированных подпроцессах Spark (`2g` heap для стандартных операций и `3g` для полного GBT).
- [`pipeline_candidate.py`](../src/flight_predict/pipeline_candidate.py) запускает изолированный синтетический прогон кандидата в `artifacts/candidates/<id>/` с валидацией идентификатора против обхода путей и символических ссылок.
- [`pipeline_figures.py`](../src/flight_predict/pipeline_figures.py) формирует графики оркестратора в `docs/pipeline/figures/`.
- [`pipeline.py`](../src/flight_predict/pipeline.py) описывает DAG, проверяет отсутствие циклов сортировкой Кана, управляет выполнением и предоставляет единый CLI `python -m flight_predict.pipeline`.

## Граф зависимостей

Логический граф из девяти узлов приведён в [описании DAG](pipeline/pipeline_dag.mmd).

1. `ingestion` загружает архивы Bronze ZIP и формирует `docs/data-acquisition/manifest.json`.
2. `eda` (зависит от `ingestion`) строит независимую исследовательскую сводку `docs/exploratory-analysis/summary.json`.
3. `etl` (зависит от `ingestion`) подготавливает слой Silver v1 и `processed_manifest.json`.
4. `features` (зависит от `etl`) собирает слой Gold v1, препроцессор из 110 компонент и `feature_manifest.json`.
5. `training` (зависит от `features`) обучает модели в `artifacts/models/` и обновляет `model_registry.json`.
6. `validation` (зависит от `training`) формирует пороги, калибровку и кривые в `docs/model-evaluation/`.
7. `release_lock` (зависит от `validation`) фиксирует `release_manifest.json` после выбора порога и до расчёта прогнозов и итоговых метрик на тестовой выборке.
8. `test_evaluation` (зависит от `release_lock` и `features`) однократно вычисляет `test_report.json` и `test_metrics.json`.
9. `release_verification` (зависит от `release_lock` и `test_evaluation`) проверяет отчёт о проверке целостности `test_report_integrity.json`.

## Централизованная конфигурация и CLI

Единая конфигурация описана в [`configs/pipeline.json`](../configs/pipeline.json), где заданы период 2023–2024 годов, границы выборок, пути слоёв и отчётов, профили Spark, лимиты ресурсов, контракты Silver v1 и Gold v1, настройки `Pipeline v1`, контракт синтетического кандидата `candidate_mode` и эвристики мониторинга. Сохранённая конфигурация и её `config_fingerprint` записываются в каталог каждого запуска (`resolved_config.json`), не изменяя отпечаток итоговой модели (`a387bd80781624c5835b817a0538f5ff8a1db5d821aa008b64ebc187e2c67b1c`).

Оркестратор `python -m flight_predict.pipeline` поддерживает несколько режимов работы.

- `--mode plan` формирует порядок выполнения, сверяет целостность артефактов и основные параметры конфигурации без изменения данных. При повреждении или отсутствии зависимости итоговой модели узел получает статус `BLOCKED_BY_ACCEPTED_RELEASE` (`allowed_in_run = false`).
- `--mode verify` проверяет целостность всех локальных слоёв, моделей, отчётов валидации, итоговой модели Logistic Regression v1, отчёта `test_report_integrity.json` и контрольных сумм в [`configs/trusted-release.json`](../configs/trusted-release.json).
- `--mode run` выполняет только недостающие шаги конвейера с повторным использованием подтверждённых результатов. Перезапись или переобучение зависимостей итоговой модели (`ingestion`, `etl`, `features`, `training`, `validation`, `release_lock`, `test_evaluation`) запрещены. Допускается лишь проверка и восстановление идентичного `test_report_integrity.json`.
- `--mode resume [--run-id <id>]` возобновляет прерванный запуск, повторно проверяя успешные узлы и сохраняя защиту итоговой модели.
- `--mode rebuild --stages <...>` принудительно перестраивает незащищённые узлы (например, `eda`) и отклоняет попытку перестроить любую зависимость итоговой модели.
- `--mode train-candidate-synthetic --candidate-id <id> [--candidate-source synthetic]` запускает изолированный синтетический эксперимент в `artifacts/candidates/<id>/`, возвращает реальный код завершения и отклоняет запрос `--candidate-source real` с кодом выхода 2.
- `--mode monitor` формирует сводку мониторинга по сохранённым отчётам.

Для будущего обучения кандидата на новом независимом реальном наборе данных потребуются свежие архивы BTS за период вне `2023-01..2024-12` (без повторного использования тестового окна второго полугодия 2024 года), отдельные каталоги слоёв и моделей без перезаписи итоговой модели, а также соблюдение ресурсного профиля WSL2/Spark.

## Идемпотентность, состояние и возобновление

Повторное использование результатов (`SKIPPED`) допускается только при одновременной проверке входных зависимостей, совпадении основных параметров конфигурации (период данных, границы выборок, версии схем Silver v1 и Gold v1, профиль Spark `default`, гиперпараметры и seed из `configs/training.json`, `auc_bins`, порог и правила классификации), `config_fingerprint` и наличия и целостности выходных артефактов.

Файлы состояния в `artifacts/pipeline/runs/<run_id>/` и `latest_run.json` записываются атомарно через временные файлы и `os.replace`. Статус `SUCCESS` выставляется только после проверки выходных артефактов. При сбое узел переходит в `FAILED`, транзитивно зависимые узлы переводятся в `BLOCKED`, временная рабочая директория удаляется, а CLI завершается с кодом 1.

## Защита тестовой выборки и целостности модели

Двухфазная граница оценки сохраняется автоматически, так как `release_lock` в графе предшествует `test_evaluation`, а повторный запуск не изменяет порог 0,225. Целостность итоговой модели защищена отчётом о проверке целостности `artifacts/releases/fp007-v1/test_report_integrity.json` ([сводка](pipeline/release_integrity.json)) и версионированными контрольными суммами [`configs/trusted-release.json`](../configs/trusted-release.json).

- `release_manifest_sha256` равен `821e9bd3f1f3e8e35f5a3e5ddbc75246a204e4feda84ce0dec2a5bd406f99a40`.
- `test_report_sha256` равен `84378d6781b01427f2b704dfc293e02366e867b0429399296d5f4721cb041400` (4 460 байт).
- `test_metrics_sha256` равен `87ba524ae4d8d3cd835b6a23466187542d6283621dd6b36abcb4da4dad6f57a2` (4 396 байт).
- `test_metrics_canonical_sha256` равен `17c4732dcfe2b141b4b633aa902b7142d407f9a7856c68637add74a2d578c955`.

Проверка обнаруживает подмену любого из файлов или согласованное изменение обоих отчётов даже при удалении `test_report_integrity.json`. Если исходные отчёты побайтово совпадают с доверенными суммами, оркестратор допускает безопасное восстановление отсутствующего отчёта о проверке.

## Мониторинг данных и оценок риска

- Модуль `monitor_gold_data` контролирует объём, долю `ml_eligible` (98,43% в Silver), баланс меток, пропуски и доли `OTHER` в обучении (`route_OTHER = 95,90%`, `origin_OTHER = 47,80%`, `destination_OTHER = 47,83%`), размерность вектора 110, отсутствие некорректных значений и долю импутаций `scheduled_duration_imputed`. В отчёте фиксируется ограничение, связанное с единственным примером импутации длительности в обучающей выборке при коэффициенте LR `+4,3976`.
- Модуль `monitor_predictions` вычисляет среднюю оценку риска, квантили `p05..p99`, долю предупреждений, доли неизвестных категорий и опциональные метрики качества при наличии меток. Пороги тревог носят характер инженерных эвристик и не запускают автопереобучение.
- Сервис `FlightPredictionService` возвращает обратно совместимые поля предупреждений (`has_warnings`, `warnings`, `warning_messages`) с кодами `MISSING_SCHEDULED_DURATION`, `UNKNOWN_CARRIER`, `UNKNOWN_ORIGIN`, `UNKNOWN_DESTINATION` и `UNKNOWN_ROUTE` без искажения оценки риска.

## Результаты проверок конвейера

Многомиллионные слои данных повторно не пересчитывались. Сквозной запуск с нуля проверен в изолированном временном каталоге на синтетическом наборе из 40 строк и 3 месяцев, а на реальных данных подтверждены планирование, проверка и повторное использование результатов.

| Сценарий | Статус | Длительность, с | Проверено и выполнено | Примечание |
| --- | --- | ---: | --- | --- |
| A. Планирование (`plan`, реальные данные) | PASS | 23,6343 | 9 из 9 узлов пропущены, 0 выполнений | Файлы и модели не изменялись |
| B. Проверка (`verify`, реальные артефакты) | PASS | 15,9353 | Все 8 уровней и итоговая модель | Полная проверка SHA-256 и отчётов |
| C. Идемпотентный запуск (`run`) | SUCCESS | 17,0767 | 9 из 9 узлов `SKIPPED` | Переобучение и тест не запускались |
| D. Сквозной синтетический прогон | SUCCESS | 103,9984 | 7 узлов `SUCCESS`, 1 `SKIPPED` | Изолированная временная папка |
| E. Сбой на валидации и возобновление | PASS | 47,7852 / 21,1205 | 4 `SUCCESS`, 1 `FAILED`, 3 `BLOCKED`, затем 5 `SKIPPED` и 3 `SUCCESS` | Подтверждён ненулевой код выхода и продолжение с места сбоя |
| F. Имитация подмены отчётов на копиях | PASS | < 0,1 | Обнаружена подмена обоих отчётов | Реальные файлы не изменялись |

Минимальный зафиксированный остаток на диске `/mnt/c` составил 41,11 ГиБ при требуемом пороге 15 ГиБ и доступной памяти WSL2 около 7,1 ГиБ.

## Автоматизированное тестирование

В [`tests/test_pipeline.py`](../tests/test_pipeline.py) тестируются DAG, обнаружение циклов, основные параметры конфигурации, `plan`, пропуск подтверждённых узлов, реакция на повреждённые артефакты, обработка сбоев и `BLOCKED`, `resume`, защита зависимостей итоговой модели в `plan`, `run` и `rebuild`, валидация `candidate_id` (включая символические ссылки и обход каталогов), коды завершения CLI (0, 1, 2), защита от одновременной подмены тестовых отчётов, мониторинг и предупреждения инференса.

После доработки защиты конвейера выполнены повторные проверки без переобучения моделей и пересчёта выборок.

- В наборе `tests/test_pipeline.py` пройдены 9 тестов за 54,12 с.
- Полный прогон `python -m pytest -q` на момент доработки оркестратора прошёл 69 тестов за 217,73 с.
- Вызов `python -m flight_predict.pipeline --mode plan` запланировал пропуск всех 9 узлов при 0 заблокированных узлов.
- Вызов `python -m flight_predict.pipeline --mode verify` вернул статус `PASS` с подтверждением неизменности итоговой модели.
- Вызов `python -m flight_predict.pipeline --mode run` завершился со статусом `SUCCESS`, пропустив все 9 узлов без повторных вычислений.

## Визуализации и артефакты конвейера

Файлы отчётов сохранены в [каталоге артефактов](pipeline/) и включают [summary.json](pipeline/summary.json), [pipeline_dag.mmd](pipeline/pipeline_dag.mmd), [pipeline_run_manifest.json](pipeline/pipeline_run_manifest.json), [stage_results.csv](pipeline/stage_results.csv), [artifact_verification.json](pipeline/artifact_verification.json), [release_integrity.json](pipeline/release_integrity.json), [monitoring_report.json](pipeline/monitoring_report.json), [recovery_test.json](pipeline/recovery_test.json), [synthetic_run.json](pipeline/synthetic_run.json), [resource_metrics.json](pipeline/resource_metrics.json) и [execution-log.txt](pipeline/execution-log.txt).

Графики в форматах PNG шириной 1 920 пикселей и SVG находятся в `docs/pipeline/figures/`.

1. [Логический DAG и архитектура конвейера](pipeline/figures/01-pipeline-dag.png).
2. [Историческое время вычислений и запуски оркестратора](pipeline/figures/02-run-statuses-and-timings.png).
3. [Сценарий обработки сбоя и возобновления](pipeline/figures/03-error-recovery-flow.png).
4. [Мониторинг данных Gold и оценок риска](pipeline/figures/04-monitoring-report.png).

## Интеграция с аналитическим дашбордом и ограничения

Интеграция оркестратора и веб-интерфейса на Streamlit реализована и проверена в модулях [`dashboard/views/pipeline.py`](../dashboard/views/pipeline.py) и [`dashboard/services/predictor.py`](../dashboard/services/predictor.py).

- Раздел «Конвейер и мониторинг» считывает структуру DAG через `build_dag` и сохранённые состояния из `artifacts/pipeline/` (или исторический снимок из `docs/pipeline/` при отсутствии локальных запусков), отображает переведённые статусы узлов, длительности и предупреждения мониторинга, включая ограничение по импутации длительности.
- Сервис инференса дашборда перед созданием `SparkSession` проверяет целостность итоговой модели Logistic Regression v1 относительно доверенных сумм [`configs/trusted-release.json`](../configs/trusted-release.json) и загружает `FlightPredictionService.from_release(...)` с отображением предупреждений о качестве входа рядом с результатом прогноза.

К существенным ограничениям реализации относятся следующие условия.

- Оркестратор рассчитан на последовательное выполнение на одном вычислительном узле WSL2.
- В проекте отсутствует распределённый планировщик задач.
- Полный сквозной прогон с нуля проверен только на изолированном синтетическом наборе из 40 строк и не воспроизводит реальные объёмы BTS.
- На реальных данных (13,9 млн записей, около 1,8 часа полного пересчёта) оркестратором подтверждены проверка целостности и повторное использование ранее вычисленных результатов без запуска пересчёта.
- Модель сохраняет ограничение при отсутствии плановой длительности рейса `CRSElapsedTime` (`n = 1` в обучении, коэффициент `+4,3976`), поэтому такие прогнозы всегда сопровождаются предупреждением `MISSING_SCHEDULED_DURATION`.
