# FlightPredict

Учебный проект магистратуры УрФУ по дисциплине «Автоматизация машинного обучения-2». Цель проекта — оценивать вероятность задержки прибытия рейса на **15 минут или более**, чтобы заранее выделять рейсы, требующие внимания.

## Данные

Планируемый источник — [BTS Reporting Carrier On-Time Performance](https://www.transtats.bts.gov/Fields.asp?gnoyr_VQ=FGJ) за 2023–2024 годы. Предварительная оценка объёма — около 14 млн записей. Ожидаемые поля включают дату рейса, перевозчика, аэропорты, расписание и фактическую задержку прибытия. Фактический объём, состав полей и правила формирования целевой переменной будут проверены на этапах работы с данными.

## Стек и архитектура

На FP-001 Python и PySpark запускают локальную SparkSession. Spark SQL выполняет преобразования и записывает результат в Apache Parquet со сжатием Snappy. PyArrow проверяет метаданные Parquet в smoke-тесте. Тесты запускаются через pytest, исходный код хранится в GitHub.

Планируемый поток данных: выгрузки BTS → подготовка и признаки в Spark → Parquet/Snappy → Logistic Regression и Gradient Boosted Trees в Spark MLlib → оценка качества → Streamlit и Plotly для визуализации и интерфейса прогноза. Yandex DataSphere и Yandex Object Storage предусмотрены для финального этапа.

## Структура репозитория

| Путь | Назначение |
| --- | --- |
| `src/flight_predict/` | Python-пакет, фабрика SparkSession и smoke-тест |
| `scripts/` | Установка проектного окружения в WSL2 |
| `tests/` | Модульные и интеграционный тесты |
| `configs/`, `notebooks/`, `dashboard/` | Зарезервированы для следующих этапов |
| `data/raw/`, `data/processed/` | Локальные исходные и обработанные данные |
| `artifacts/` | Локальные результаты вычислений |
| `docs/` | Контекст проекта и отчёт FP-001 |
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

Реализован FP-001. Сведения об окружении и результатах запусков приведены в [отчёте FP-001](docs/FP-001.md). Цели, ограничения и критерии приёмки описаны в [контексте проекта](docs/PROJECT_CONTEXT.md).
