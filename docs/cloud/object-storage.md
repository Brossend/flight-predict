# Публикация артефактов в Yandex Object Storage

Артефакты итоговой модели, метаданные, отчёты и визуализации FlightPredict загружены в университетский бакет Object Storage `flightpredict-team4-lyamtsev` и проверены обратной загрузкой с побайтовой сверкой SHA-256 и восстановлением модели в Apache Spark 4.1.4. Контрольный запуск в среде Yandex DataSphere не выполнялся и остаётся отдельным последующим этапом.

## Параметры облачного размещения

| Параметр | Значение |
| --- | --- |
| Облако | `urfu-ml-automation-2026` (`b1gu54ms6upp3h6acs9p`) |
| Каталог | `team-4` (`b1gt0hsgglqfg5jdm0jv`) |
| Бакет | `flightpredict-team4-lyamtsev` (`s3://flightpredict-team4-lyamtsev/`) |
| Консоль управления | [Бакет в Yandex Cloud Console](https://console.yandex.cloud/folders/b1gt0hsgglqfg5jdm0jv/storage/buckets/flightpredict-team4-lyamtsev) |
| Максимальный размер | 1 ГБ (1 073 741 824 байт) |
| Класс хранения | `STANDARD` |
| Количество объектов | 38 |
| Общий объём комплекта | 2 767 751 байт (2,6395 МиБ, 0,2578% квоты) |
| Версия исходного кода | [`c2f4cb20d544843279ea7686abf18fe9b9745e0b`](https://github.com/Brossend/flight-predict/tree/c2f4cb20d544843279ea7686abf18fe9b9745e0b) |

Заявленная политика доступа бакета разрешает обращение только с авторизацией (публичный доступ и версионирование отключены). В CLI создан отдельный профиль `flightpredict-urfu` без статических S3-ключей и сервисных аккаунтов.

## Состав опубликованного комплекта

В бакете размещены ключевые объекты из актуальной структуры репозитория. Полные исходные архивы BTS и слои Parquet (Silver и Gold) в облако не загружались. Полный перечень ключей, размеров и SHA-256 приведён в [манифесте публикации](storage-manifest.json).

| Путь в бакете | Исходный файл и назначение |
| --- | --- |
| `README.md` | Паспорт комплекта в корне бакета, метрики теста, ограничения и команды проверки |
| `models/logistic-regression-v1.zip` | Копия переносимого архива `artifacts/portable/fp007-v1-portable.zip` (31 916 байт, SHA-256 `cee291c413e5fb6e915a98e89e4eb48cc98527b9597c7264518dd5c7fd999e59`) без пересборки |
| `metadata/release-manifest.json` | Оригинальный манифест релиза из `artifacts/releases/fp007-v1/release_manifest.json` (4 598 байт) |
| `metadata/trusted-release.json` | Эталонный файл контрольных сумм [trusted-release.json](../../configs/trusted-release.json) |
| `metadata/release-verification.json` | Актуальный отчёт проверки пакета из [portable_verification.json](../reproducibility/regression/portable_verification.json) |
| `metadata/feature-schema.json` | Схема 110 признаков из [feature_schema.json](../feature-engineering/feature_schema.json) |
| `metadata/checksums.sha256` | Контрольные суммы SHA-256 для 37 остальных объектов комплекта (без включения самого себя) |
| `reports/model-evaluation.md` | Копия [отчёта оценки качества](../model-evaluation.md) с адаптированными ссылками на бакет и GitHub |
| `reports/project-summary.md` | Копия [сводки показателей проекта](../reproducibility/project_summary.md) с адаптированными ссылками |
| `reports/test-metrics.json` | Итоговые метрики теста из [test_metrics.json](../model-evaluation/test_metrics.json) (4 396 байт) |
| `reports/validation-metrics.json` | Метрики валидации из [validation_metrics.json](../model-evaluation/validation_metrics.json) |
| `reports/confusion-matrices.csv` | Матрицы ошибок из [confusion_matrices.csv](../model-evaluation/confusion_matrices.csv) |
| `reports/experiment-results.csv` | Сводка обучения из [experiment_results.csv](../model-training/experiment_results.csv) |
| `notebooks/datasphere_release_check.ipynb` | Контрольный ноутбук [datasphere_release_check.ipynb](../../notebooks/datasphere_release_check.ipynb) |
| `samples/inference-examples.json` | Восемь контрольных сценариев из [inference_examples.json](../model-evaluation/inference_examples.json) |
| `figures/model-evaluation/` | Девять графиков оценки модели из [графиков оценки](../model-evaluation/figures/) |
| `figures/data-processing/` | Пять графиков обработки данных Spark из [графиков ETL](../data-processing/figures/) |
| `figures/dashboard/` | Девять актуальных скриншотов веб-приложения из [скриншотов дашборда](../dashboard/screenshots/) |

## Результаты загрузки и проверки целостности

- Загрузка выполнена 7 декабря 2026 года через локальный PowerShell с `17:28:38.714 UTC` по `17:29:27.521 UTC` (интервал 48,807 с).
- Все 38 объектов загружены в класс `STANDARD` с прямыми слешами в ключах, затем полностью скачаны во временный локальный каталог.
- Независимая побайтовая сверка всех 38 скачанных файлов, 37 записей в `metadata/checksums.sha256` и ссылок в скачанных Markdown-документах показала `0` расхождений и `0` битых ссылок.
- Скачанный архив `models/logistic-regression-v1.zip` распакован в отдельный временный каталог WSL2 и проверен командой `python -m flight_predict.portable check <dir> --trusted-checkpoint configs/trusted-release.json --reference-root .` на Spark 4.1.4. Подтверждён статус `PASS` по 38 файлам полезной нагрузки, размер модели 6 268 байт, совпадение всех пяти контрольных прогнозов с максимальным отклонением `0.0` (при допуске `1e-9`) и отклонение трёх некорректных входов.
- Подробные результаты зафиксированы в [отчёте проверки бакета](storage-verification.json) и [журнале публикации](storage-execution-log.txt).

## Расходы, ресурсы и открытые проверки

Весь размещённый объём (`2 767 751` байт или `0,002578 GiB`), операции загрузки и чтения (~40 `PUT`/`LIST` и ~40 `GET`/`LIST`) и трафик обратной скачки (`2,64 МиБ`) укладываются в ежемесячные нетарифицируемые лимиты Yandex Object Storage для класса `STANDARD` в зоне `ru-central1` (1 ГБ хранения, 10 000 операций записи/списка, 100 000 операций чтения и 100 ГБ исходящего трафика в месяц). Ожидаемые списания при сохранении данного объёма составляют `0,00 RUB`; ориентировочный расчёт без учёта бесплатного лимита (около 0,0061 руб/мес за хранение) приведён в [оценке стоимости](storage-cost-estimate.json).

В рамках публикации не создавались виртуальные машины Compute, кластеры Data Proc, проекты DataSphere, GPU-ресурсы и статические ключи доступа, что зафиксировано в [реестре облачных ресурсов](resource-inventory.json).

Из-за TLS-прокси песочницы прямое чтение ACL бакета, списка ресурсов каталога и фактического биллинга из среды агента завершилось с ошибкой проверки сертификата, поэтому три проверки требуют отдельного запуска в локальной консоли PowerShell (без подключения личных платёжных аккаунтов):

1. Проверка фактических параметров и ACL бакета (`yc --profile flightpredict-urfu storage bucket get flightpredict-team4-lyamtsev --full --format json`, `yc --profile flightpredict-urfu storage s3api get-bucket-acl --bucket flightpredict-team4-lyamtsev --format json`).
2. Инвентаризация ресурсов каталога `team-4` (`compute instance list`, `dataproc cluster list`, `datasphere project list`, `iam service-account list`).
3. Проверка фактических начислений университетского платёжного аккаунта в консоли биллинга Yandex Cloud.

## Скриншоты для учебного отчёта

После проверки в консоли управления Yandex Cloud пользователю рекомендуется сохранить для отчёта следующие снимки экрана:

1. Список бакетов каталога `team-4` с видимым именем `flightpredict-team4-lyamtsev`, классом `STANDARD`, квотой 1 ГБ и текущей занятостью.
2. Корневое содержимое бакета `flightpredict-team4-lyamtsev` с видимыми каталогами и файлом `README.md`.
3. Содержимое каталогов `models/` и `metadata/` с размером `logistic-regression-v1.zip` (31 916 байт).
4. Вкладка настроек доступа и публичности бакета (подтверждение доступа только с авторизацией и отключённого версионирования).
5. Раздел биллинга или детализации потребления с отсутствием платных вычислительных ресурсов сверх Object Storage.

## Инструкция восстановления из бакета

Для автономного воспроизведения модели из опубликованного комплекта описана [инструкция восстановления](../reproducibility/restore.md). После скачивания архива из Object Storage проверьте его SHA-256 и выполните команду из корня репозитория FlightPredict.

~~~bash
yc --profile flightpredict-urfu storage s3 cp --recursive s3://flightpredict-team4-lyamtsev/ ./flightpredict-bucket/
cd ./flightpredict-bucket && sha256sum -c metadata/checksums.sha256
unzip ./models/logistic-regression-v1.zip -d ./extracted-bundle
python -m flight_predict.portable check ./extracted-bundle \
  --trusted-checkpoint configs/trusted-release.json \
  --reference-root .
~~~
