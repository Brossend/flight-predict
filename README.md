# FlightPredict

Учебный проект магистратуры УрФУ по дисциплине «Автоматизация машинного обучения-2». Цель проекта — оценивать вероятность задержки прибытия рейса на **15 минут или более**, чтобы заранее выделять рейсы, требующие внимания.

## Данные

Источник — [BTS Reporting Carrier On-Time Performance (1987-present)](https://www.transtats.bts.gov/Fields.asp?gnoyr_VQ=FGJ). Проверенный набор за 2023–2024 годы содержит 13 926 960 записей в 24 ZIP-архивах. Месячные объёмы, контрольные суммы и полный исходный заголовок CSV приведены в [манифесте FP-002](docs/fp-002/manifest.json). `ArrDel15` обозначает задержку прибытия на 15 минут или более.

## Стек и архитектура

На FP-001 Python и PySpark запускают локальную SparkSession. Spark SQL выполняет преобразования и записывает результат в Apache Parquet со сжатием Snappy. PyArrow проверяет метаданные Parquet в smoke-тесте. Тесты запускаются через pytest, исходный код хранится в GitHub.

Поток данных: выгрузки BTS → подготовка и признаки в Spark → Parquet/Snappy → Logistic Regression и Gradient Boosted Trees в Spark MLlib → оценка качества → локальное приложение Streamlit и Plotly. Yandex DataSphere и Yandex Object Storage предусмотрены для финального этапа.

## Структура репозитория

| Путь | Назначение |
| --- | --- |
| `src/flight_predict/` | SparkSession, загрузчик BTS, EDA, Silver ETL, бенчмарки, подготовка Gold, обучение, оценка, инференс и оркестратор ML-пайплайна |
| `scripts/` | Установка проектного окружения в WSL2 |
| `tests/` | Модульные и интеграционный тесты |
| `notebooks/` | Исполненные ноутбуки EDA, Silver ETL, подготовки признаков, обучения и оценки моделей |
| `configs/`, `dashboard/` | Конфигурации конвейера и моделей, исходники локального дашборда FP-009 |
| `data/raw/`, `data/processed/` | Локальные исходные и обработанные данные |
| `artifacts/` | Локальные результаты вычислений |
| `docs/` | Контекст проекта, отчёты этапов и манифест BTS |
| `.env.example`, `pyproject.toml`, `requirements.txt` | Параметры, метаданные пакета и фиксированные зависимости |

## Системные требования

Проверенный вариант — Windows с WSL2 и Ubuntu 24.04 x86-64. Нужны Bash, `curl`, `tar`, `sha256sum`, интернет для установки и несколько ГиБ свободного места для Python, Java, PySpark и кеша. Локальный профиль использует два потока и выделяет драйверу 2 ГиБ heap. При запуске оставьте запас памяти для ОС, JVM и процессов Python.

Скрипт устанавливает Python 3.11.18, Temurin Java 17 и зависимости в каталог проекта внутри файловой системы WSL. Git нужен для клонирования. При установленном WSL2 команды выполняются в Ubuntu из корня репозитория.

## Установка и запуск

```bash
git clone https://github.com/Brossend/flight-predict.git
cd flight-predict
bash scripts/setup-wsl.sh

runtime_dir=${FLIGHT_PREDICT_RUNTIME:-"$HOME/.local/share/flight-predict"}
export JAVA_HOME="$runtime_dir/temurin-17.0.21.1+2"
export PATH="$JAVA_HOME/bin:$PATH"
source "$runtime_dir/.venv/bin/activate"
export PYSPARK_PYTHON="$VIRTUAL_ENV/bin/python"
export SPARK_LOCAL_IP=127.0.0.1

python -m flight_predict.smoke
python -m pytest -q
```

Для нового терминала повторите команды от назначения `runtime_dir` до экспорта `SPARK_LOCAL_IP`. Если рабочая копия находится на диске Windows, откройте её из Ubuntu через `/mnt/c/…` и выполните команды из её корня. Виртуальное окружение и временные файлы Spark по умолчанию остаются в файловой системе Linux. Для изменения каталога окружения установите `FLIGHT_PREDICT_RUNTIME` в абсолютный путь до запуска установки и при активации.

Успешный smoke-тест выводит `PASS`, версию Spark, число прочитанных строк, кодек из метаданных Parquet и время. Время включает остановку SparkSession и удаление рабочего каталога. Набор pytest включает реальный запуск Spark. Для запуска только модульных тестов используйте `python -m pytest -q -m 'not integration'`.

## Локальный дашборд FP-009

В Ubuntu WSL2 выполните из корня репозитория:

```bash
bash scripts/setup-wsl.sh
runtime_dir=${FLIGHT_PREDICT_RUNTIME:-"$HOME/.local/share/flight-predict"}
"$runtime_dir/uv-0.13.7/uv" pip install --python "$runtime_dir/.venv/bin/python" \
  --constraint requirements.txt -r dashboard/requirements.txt
bash scripts/dashboard-wsl.sh
```

Приложение открывается по адресу [http://127.0.0.1:8501](http://127.0.0.1:8501). Доступны обзор, аналитика рейсов, качество моделей, единичное и пакетное прогнозирование, ML Pipeline и исторический мониторинг. Для прогнозирования нужны локальные модель LR, препроцессор и принятый манифест `fp007-v1`. Аналитика доступна по опубликованным отчётам сразу после установки.

[Отчёт FP-009](docs/FP-009.md) · [Руководство по запуску и восстановлению артефактов](dashboard/README.md)

## Получение данных BTS

Выполните из корня репозитория в активированном окружении Python. Для загрузчика достаточно стандартной библиотеки Python.

```bash
python -m flight_predict.ingestion --start 2023-01 --end 2023-01
python -m flight_predict.ingestion --start 2023-01 --end 2024-12 --plan-only
python -m flight_predict.ingestion --start 2023-01 --end 2024-12 --workers 3
```

По умолчанию ZIP, отчёты проверок и локальный манифест появляются в `data/raw/bts/`. Укажите `--directory`, чтобы выбрать другой том. Если архивы хранятся внутри виртуального диска WSL2, передайте через `--physical-volume` точку монтирования физического тома с VHDX, например `/mnt/c`. Загрузчик проверяет оба тома и оставляет по умолчанию 23 ГиБ. Для обычного каталога под `/mnt/c` свободное место физического тома доступно напрямую. `--plan-only` проверяет размеры недостающих архивов и свободное место без сохранения архивов.

Повторный запуск проверяет SHA-256 локальных ZIP и пропускает файлы с совпадающими метаданными. Если ZIP изменён или отсутствует его файл метаданных, загрузчик сообщит о проблеме. Для восстановления переместите такой ZIP и его метаданные в отдельный каталог, чтобы повторно получить оригинал. После аварийного завершения можно удалить пустой каталог `.ingestion-lock` в директории хранения, убедившись, что другой загрузчик завершён. CSV читаются потоково внутри ZIP.

## Исследовательский анализ BTS

После загрузки 24 архивов используйте активное проектное окружение с переменными Java и Spark из раздела установки. Matplotlib входит в опциональный набор `eda`, зависимости для исполнения ноутбука — в `notebook`.

```bash
"$runtime_dir/uv-0.13.7/uv" pip install --python "$VIRTUAL_ENV/bin/python" \
  --constraint requirements.txt --editable '.[eda,notebook]'
python -m flight_predict.eda --physical-volume /mnt/c
```

Для временного каталога внутри WSL укажите том, на котором расположен VHDX Ubuntu. На компьютере, где выполнен FP-003, это `/mnt/c`. Модуль проверяет наличие 15 ГиБ резерва и 8 ГиБ рабочего места перед стартом. По завершении временные CSV и аналитические Parquet удаляются. Официальные ZIP используются для чтения.

Команда выгружает агрегаты и графики в `docs/fp-003/`. Чтобы перерисовать графики из готовых таблиц, используйте `python -m flight_predict.eda --render-only`. Для контрольного месяца задайте `--start 2023-01 --end 2023-01 --output artifacts/fp-003-pilot`. [Ноутбук EDA](notebooks/03_exploratory_data_analysis.ipynb) по умолчанию открывает опубликованные агрегаты, а его опциональная ячейка вызывает ту же функцию для пересчёта.

## Построение Silver и бенчмарки

После получения 24 архивов выполните команды в активированном окружении WSL с настройками Java и Spark из раздела установки. Укажите физический том, где размещён виртуальный диск Ubuntu. В выполненных экспериментах это `/mnt/c`.

```bash
python -m flight_predict.etl --physical-volume /mnt/c
python -m flight_predict.etl_benchmark --physical-volume /mnt/c
python -m flight_predict.etl_figures
```

Формат Silver — Parquet/Snappy в `data/processed/flights/year=<год>/month=<месяц>/`. Явная схема сохраняет 109 полей BTS и добавляет технические поля. Исходные ZIP и Silver исключены из Git, отчёты и планы записываются в `docs/fp-004/`. Для запуска одного месяца задайте `--start 2023-01 --end 2023-01 --report artifacts/etl-january`. Повторный запуск проверяет контрольные суммы RAW и Silver, кодек, версию схемы и конфигурацию. С `--report artifacts/etl-replay` журнал и метаданные проверки будут записаны отдельно от опубликованного отчёта. Чтобы явно перестроить партицию внутри диапазона, добавьте `--reprocess 2023-01`.

Бенчмарк выполняется после полного ETL в отдельной SparkSession. Локальный event log создаётся во временном каталоге, после исполнения из него извлекается DAG. Для отдельной диагностики можно задать `FLIGHT_PREDICT_SPARK_EVENT_LOG_DIR` в локальный каталог. Инструкции, формулы и ограничения измерений приведены в [отчёте FP-004](docs/FP-004.md).

## Подготовка Gold для машинного обучения

Из корня репозитория в активированной среде WSL2 запустите:

```bash
python -m flight_predict.gold --physical-volume /mnt/c
python -m flight_predict.feature_figures
```

Команда проверяет все 24 партиции Silver по манифесту FP-004 и оставляет 15 ГиБ свободного места. Gold сохраняется в `data/processed/ml_ready/split=<выборка>/flight_month=<ГГГГ-ММ>/`. Препроцессор хранится в скрытом от Parquet-сканера подкаталоге `_preprocessor/`. Повторный вызов проверяет уже опубликованный набор по контрольным суммам. Для независимой пересборки используйте новый `--output` и отдельный `--report`.

[Отчёт FP-005](docs/FP-005.md) содержит методику, результаты и ограничения. [Ноутбук Feature Engineering](notebooks/05_feature_engineering.ipynb) показывает использование сохранённого препроцессора на одной записи.

## Обучение моделей

В настроенном окружении WSL2 с зависимостями `.[test,eda,notebook]` выполните:

```bash
python -m flight_predict.train --experiment suite
FLIGHT_PREDICT_SPARK_DRIVER_MEMORY=3g python -m flight_predict.train --experiment gbt
python -m flight_predict.train --verify
```

Первый запуск обучает Logistic Regression на полном train, запускает контрольную модель и пилот GBT. После оценки ресурсов отдельная команда GBT обучает ансамбль на полном train. Для обоснованного ресурсами обучения на подвыборке предусмотрен `--train-limit`. Параметры задаёт [конфигурация FP-006](configs/fp006.json). Модели сохраняются локально в `artifacts/models/`, сводные метрики и графики — в `docs/fp-006/`.

[Отчёт FP-006](docs/FP-006.md) содержит измерения, а [ноутбук](notebooks/06_model_training.ipynb) показывает сравнение на validation и инференс после загрузки.

## Оценка качества и инференс

Для воспроизведения двухфазной оценки модели и единичного инференса на зафиксированном релизе `fp007-v1`:

```bash
python -m flight_predict.evaluate --phase validation --physical-volume /mnt/c
python -m flight_predict.evaluate --phase test --physical-volume /mnt/c
python -m flight_predict.inference --flight-date 2024-08-15 --carrier AA --origin ATL --dest LAX --dep-time 2400 --arr-time 0310 --distance 1947 --duration 305
```

Подробная методика, выбор рабочего порога `0,225` по validation, независимая оценка на test, калибровка и анализ ошибок приведены в [отчёте FP-007](docs/FP-007.md) и [ноутбуке оценки](notebooks/07_model_evaluation.ipynb).

## Автоматизация ML-пайплайна (FP-008)

Единый оркестратор `python -m flight_predict.pipeline` использует централизованную конфигурацию [configs/pipeline.json](configs/pipeline.json), версионированный контрольный снимок [configs/fp007_v1_trusted.json](configs/fp007_v1_trusted.json), DAG зависимостей с защитой всех стадий-зависимостей релиза `fp007-v1`, квитанцию целостности тестового отчёта, мониторинг и возобновление после сбоев.

Основные команды из корня репозитория в активированном окружении WSL2:

```bash
# Просмотр плана выполнения без изменения файлов и моделей
python -m flight_predict.pipeline --mode plan

# Полная проверка целостности существующих артефактов и релиза fp007-v1
python -m flight_predict.pipeline --mode verify

# Идемпотентный запуск конвейера (корректные этапы пропускаются)
python -m flight_predict.pipeline --mode run

# Возобновление неуспешного или прерванного запуска
python -m flight_predict.pipeline --mode resume

# Изолированный синтетический прогон кандидата в artifacts/candidates/<id>/ (не обучает на реальных данных)
python -m flight_predict.pipeline --mode train-candidate-synthetic --candidate-id demo-cand-1

# Сводка мониторинга данных и прогнозных оценок
python -m flight_predict.pipeline --mode monitor

# Единичный прогноз по зафиксированному релизу fp007-v1 (с предупреждениями качества входа)
python -m flight_predict.inference --flight-date 2024-08-15 --carrier AA --origin ATL --dest LAX --dep-time 2400 --arr-time 0310 --distance 1947 --duration 305
```

Подробности архитектуры, проверки сценариев A–F, мониторинга и восстановления приведены в [отчёте FP-008](docs/FP-008.md).

## Настройка Spark

Для пользовательских параметров скопируйте `.env.example` в `.env` и загрузите файл в Bash.

```bash
cp .env.example .env
set -a
source .env
set +a
```

Параметры по умолчанию — `local[2]`, `2g` driver memory, 4 shuffle partitions, `snappy`, уровень логирования `WARN` и имя `FlightPredict`. Рабочий каталог по умолчанию — `flight-predict-spark` в системной временной директории Python. Smoke-тест всегда проверяет именно Snappy. Для применения параметров запуска, включая объём heap, создавайте локальную сессию в новом процессе Python. В вычислительных функциях можно принимать готовую SparkSession и передавать туда сессию окружения исполнения.

## Текущий статус

Реализованы FP-001–FP-008.1 (оркестратор ML-пайплайна с защитой зависимостей релиза `fp007-v1`, доверенными контрольными суммами, проверкой материальной конфигурации и мониторингом). План этапов и порядок приёмки описаны в [контексте проекта](docs/PROJECT_CONTEXT.md).
