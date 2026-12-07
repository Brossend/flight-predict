# FlightPredict

Учебный проект УрФУ по автоматизации машинного обучения. FlightPredict оценивает риск **задержки прибытия на 15 минут или более** по плановым параметрам состоявшегося рейса. Дашборд показывает историческую аналитику рейсов США и выполняет единичные и пакетные прогнозы с сохранённым релизом.

## Основные результаты

Обработано **13 926 960** записей с января 2023 по декабрь 2024 года. В Gold вошли **13 708 650** рейсов с **110** признаками на рейс. Рабочая модель Logistic Regression использует порог `0.225` и правило `score > threshold`. На независимой тестовой выборке ROC-AUC составил **0,646630**, PR-AUC **0,311794**, recall **0,468723**, F1 **0,371949**. [Результаты оценки](docs/fp-007/test_metrics.json)

## Данные и архитектура

Данные публикует U.S. Bureau of Transportation Statistics в наборе Reporting Carrier On-Time Performance. Поле `ArrDel15` отмечает задержку прибытия от 15 минут. [Словарь BTS](https://www.transtats.bts.gov/Fields.asp?gnoyr_VQ=FGJ), [Манифест загрузки](docs/fp-002/manifest.json)

**BTS → Bronze → Spark SQL → Silver → признаки → Gold → Spark MLlib → оценка и релиз → Streamlit**

| Слой | Содержимое | Физический объём |
| --- | --- | ---: |
| Bronze | 24 исходных ZIP, 13 926 960 строк | 694 112 854 Б |
| Silver | Parquet/Snappy по году и месяцу, 13 926 960 строк | 486 095 011 Б |
| Gold | Parquet/Snappy по выборке и месяцу, 13 708 650 строк | 235 052 527 Б |

Таблица показывает разные слои. Gold содержит иной набор полей и отбирает пригодные записи. Сравнение форматов на одинаковом наборе полей, эффект партиционирования и результаты кеша описаны отдельно. [Обработка больших данных](docs/FP-004.md), [Подготовка признаков](docs/FP-005.md)

| Выборка | Период | Рейсы | Задержки ≥15 мин |
| --- | --- | ---: | ---: |
| train | 2023 | 6 743 403 | 1 386 699 |
| validation | январь - июнь 2024 | 3 403 465 | 748 647 |
| test | июль - декабрь 2024 | 3 561 782 | 701 319 |

Словари категорий и параметры импутации рассчитаны на обучающей выборке. Модель и порог выбраны на валидационной выборке. Тестовую выборку использовали для независимой оценки после фиксации релиза. [Границы выборок](docs/fp-005/split_statistics.csv), [Методика оценки](docs/FP-007.md)

## Качество моделей

| Модель | ROC-AUC (валидация) | PR-AUC (валидация) | Brier (валидация) |
| --- | ---: | ---: | ---: |
| Dummy | 0,500000 | 0,219966 | 0,171786 |
| Logistic Regression | 0,643248 | 0,322837 | 0,164219 |
| Gradient Boosted Trees | 0,630638 | 0,311492 | 0,165687 |

В отдельном эксперименте пилотный GBT обучался на 150 000 строках. [Сравнение экспериментов](docs/fp-006/validation_metrics.csv)

| Метрика `fp007-v1` | Validation | Test |
| --- | ---: | ---: |
| Precision | 0,299366 | 0,308297 |
| Recall | 0,634328 | 0,468723 |
| F1 | 0,406764 | 0,371949 |
| Accuracy | 0,593009 | 0,688323 |
| Balanced accuracy | 0,607842 | 0,605443 |
| Brier | 0,164219 | 0,150992 |
| ECE | 0,010663 | 0,010970 |

Метрики бинарной классификации рассчитаны на рабочем пороге `0.225`. На test TP = 328 724, FP = 737 532, TN = 2 122 931, FN = 372 595. [Validation](docs/fp-007/validation_metrics.json), [Test](docs/fp-007/test_metrics.json)

## Стек и структура

Python 3.11.18, Java Temurin 17, Spark/PySpark 4.1.4, Parquet/Snappy, Streamlit 1.56, Plotly 6.6 и pytest.

| Путь | Назначение |
| --- | --- |
| `src/flight_predict/` | Загрузка, Spark SQL, признаки, MLlib, релизы, инференс, DAG и мониторинг |
| `configs/` | Параметры Spark-пайплайна, обучения и доверенный снимок релиза |
| `dashboard/` | Интерфейс аналитики и прогнозов |
| `scripts/`, `tests/` | Настройка WSL, браузерные проверки и автоматические тесты |
| `notebooks/`, `docs/` | Ноутбуки, методика и компактные доказательства |
| `data/`, `artifacts/` | Локальные данные и вычислительные артефакты вне Git |

## Установка и проверка

Из корня проекта в Ubuntu WSL2:

~~~bash
bash scripts/setup-wsl.sh
runtime_dir=${FLIGHT_PREDICT_RUNTIME:-"$HOME/.local/share/flight-predict"}
export JAVA_HOME="$runtime_dir/temurin-17.0.21.1+2"
export PATH="$JAVA_HOME/bin:$PATH"
source "$runtime_dir/.venv/bin/activate"
export PYSPARK_PYTHON="$VIRTUAL_ENV/bin/python"
export SPARK_LOCAL_IP=127.0.0.1

"$runtime_dir/uv-0.13.7/uv" pip install --python "$VIRTUAL_ENV/bin/python" \
  --constraint requirements.txt -r dashboard/requirements.txt --editable '.[eda,notebook]'
python -m flight_predict.smoke
~~~

## Тестирование

Для полного тестового набора разместите принятые файлы из распакованного пакета по тем же относительным путям в рабочей копии. Достаточно каталогов `artifacts/releases/fp007-v1/`, `artifacts/models/lr/` и `data/processed/ml_ready/_preprocessor/`. Выполните `python -m pytest -q` в том же окружении. [Восстановление и проверка пакета](docs/fp-011/restore.md)

Профиль Spark по умолчанию использует `local[2]`, heap драйвера 2 ГиБ и 4 shuffle-партиции. Параметры среды перечислены в [`.env.example`](.env.example).

## Автоматизация и воспроизведение

Из активированного окружения для уже восстановленного локального набора:

~~~bash
python -m flight_predict.pipeline --mode plan
python -m flight_predict.pipeline --mode verify
python -m flight_predict.pipeline --mode run
python -m flight_predict.pipeline --mode monitor
~~~

Конвейер проверяет зависимости, пропускает подтверждённые узлы и защищает рабочий релиз. Для полной проверки нужны локальные Bronze, Silver, Gold и артефакты обучения и оценки. Для восстановления модели достаточно переносимого ZIP. Команды исходных вычислений и требования к ресурсам приведены в технических отчётах. [Автоматизация конвейера](docs/FP-008.md), [Оглавление](docs/PROJECT_CONTEXT.md)

## Инференс и дашборд

Восстановите локальные артефакты по [инструкции](docs/fp-011/restore.md) или [руководству дашборда](dashboard/README.md). При стандартной раскладке файлов:

~~~bash
python -m flight_predict.inference --flight-date 2024-08-15 --carrier AA \
  --origin ATL --dest LAX --dep-time 0815 --arr-time 1020 --distance 1947 --duration 305
bash scripts/dashboard-wsl.sh
~~~

Дашборд доступен по адресу [http://127.0.0.1:8501](http://127.0.0.1:8501). Аналитические разделы читают опубликованные агрегаты, а валидный запрос прогноза загружает одну переиспользуемую SparkSession. Пакетный CSV поддерживает до 1 000 записей и 5 МиБ. [Аналитический дашборд](docs/FP-009.md)

![Обзор FlightPredict](docs/fp-009/screenshots/01-overview.png)

[Все скриншоты](docs/fp-009/screenshots/), [Браузерные проверки](docs/fp-009/ui_test_results.json)

## Ограничения

Признаки описывают плановые характеристики. Отмены, перенаправления, длительность задержки, оперативная погода и текущая обстановка вне области модели. Данные BTS относятся к 2023–2024 годам. Пропущенная длительность вызывает предупреждение о низкой представленности таких записей в train.

## Облачное размещение

Доступ к университетской организации Yandex Cloud получен. Бакет Object Storage создан и пока пуст. Загрузка файлов и проверка в DataSphere ещё не выполнены. Подготовлены локальный пакет и контрольный ноутбук. [Состав комплекта для Object Storage](docs/cloud-publication.md)

## Документация
[Проверка воспроизводимости](docs/FP-011.md), [Сводка проекта](docs/fp-011/project_summary.md), [Оглавление документации](docs/PROJECT_CONTEXT.md)
