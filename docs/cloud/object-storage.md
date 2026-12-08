# Публикация артефактов в Yandex Object Storage

Артефакты итоговой модели, метаданные, отчёты и визуализации FlightPredict опубликованы в университетском бакете Yandex Object Storage `flightpredict-team4-lyamtsev` и проверены обратной скачкой с побайтовой сверкой SHA-256, восстановлением модели в Apache Spark 4.1.4, проверкой параметров безопасности через YC CLI и последующей контрольной проверкой в Yandex DataSphere.

## Параметры облачного размещения и безопасность

| Параметр | Значение |
| --- | --- |
| Организация | `organization-elenaasmyslovskikh-netology` |
| Облако | `urfu-ml-automation-2026` (`b1gu54ms6upp3h6acs9p`) |
| Каталог | `team-4` (`b1gt0hsgglqfg5jdm0jv`) |
| Бакет | `flightpredict-team4-lyamtsev` (`s3://flightpredict-team4-lyamtsev/`) |
| Консоль управления | [Бакет в Yandex Cloud Console](https://console.yandex.cloud/folders/b1gt0hsgglqfg5jdm0jv/storage/buckets/flightpredict-team4-lyamtsev) |
| Максимальный размер | 1 ГиБ (1 073 741 824 байт) |
| Класс хранения | `STANDARD` |
| Версионирование | `VERSIONING_DISABLED` |
| Анонимный доступ | Отключён (`read = false`, `list = false`, `config_read = false`) |
| Расширенные ACL | Отсутствуют (`acl = {}`) |
| Количество объектов | 38 |
| Общий объём комплекта | 2 767 751 байт (2,64 МиБ, 0,002578 ГиБ, 0,2578% квоты 1 ГиБ) |
| Версия публикации | [`c2f4cb20d544843279ea7686abf18fe9b9745e0b`](https://github.com/Brossend/flight-predict/tree/c2f4cb20d544843279ea7686abf18fe9b9745e0b) |

Параметры бакета и политика доступа подтверждены командами `yc storage bucket get` и `yc storage s3api get-bucket-acl` в локальном профиле `flightpredict-urfu` без создания статических S3-ключей и сервисных аккаунтов.

## Состав опубликованного комплекта

В бакете размещены ключевые объекты из актуальной структуры репозитория. Полные исходные архивы BTS и слои Parquet (Silver и Gold) в облако не загружались. Полный перечень ключей, размеров и SHA-256 зафиксирован в [манифесте публикации](storage-manifest.json).

| Путь в бакете | Исходный файл и назначение |
| --- | --- |
| `README.md` | Паспорт комплекта в корне бакета, метрики теста, ограничения и команды проверки |
| `models/logistic-regression-v1.zip` | Побайтовая копия [fp007-v1-portable.zip](../../artifacts/portable/fp007-v1-portable.zip) без пересборки (31 916 байт, SHA-256 `cee291c413e5fb6e915a98e89e4eb48cc98527b9597c7264518dd5c7fd999e59`) |
| `metadata/release-manifest.json` | Неизменяемый манифест релиза из [release_manifest.json](../model-evaluation/release_manifest.json) (4 598 байт) |
| `metadata/trusted-release.json` | Эталонный файл контрольных сумм [trusted-release.json](../../configs/trusted-release.json) |
| `metadata/release-verification.json` | Отчёт локальной проверки пакета [portable_verification.json](../reproducibility/regression/portable_verification.json) |
| `metadata/feature-schema.json` | Схема 110 признаков из [feature_schema.json](../feature-engineering/feature_schema.json) |
| `metadata/checksums.sha256` | Контрольные суммы SHA-256 для 37 остальных объектов комплекта (без включения самого себя) |
| `reports/model-evaluation.md` | Копия [отчёта оценки качества](../model-evaluation.md) с адаптированными ссылками на бакет и GitHub |
| `reports/project-summary.md` | Копия [сводки показателей проекта](../reproducibility/project_summary.md) с адаптированными ссылками |
| `reports/test-metrics.json` | Итоговые метрики теста из [test_metrics.json](../model-evaluation/test_metrics.json) (4 396 байт) |
| `reports/validation-metrics.json` | Метрики валидации из [validation_metrics.json](../model-evaluation/validation_metrics.json) |
| `reports/confusion-matrices.csv` | Матрицы ошибок из [confusion_matrices.csv](../model-evaluation/confusion_matrices.csv) |
| `reports/experiment-results.csv` | Сводка обучения из [experiment_results.csv](../model-training/experiment_results.csv) |
| `notebooks/datasphere_release_check.ipynb` | Контрольный ноутбук версии публикации бакета |
| `samples/inference-examples.json` | Восемь контрольных сценариев из [inference_examples.json](../model-evaluation/inference_examples.json) |
| `figures/model-evaluation/` | Девять графиков оценки модели из [графиков оценки](../model-evaluation/figures/) |
| `figures/data-processing/` | Пять графиков обработки данных Spark из [графиков ETL](../data-processing/figures/) |
| `figures/dashboard/` | Девять скриншотов веб-приложения из [скриншотов дашборда](../dashboard/screenshots/) |

## Результаты загрузки и проверки целостности

- Загрузка в бакет `flightpredict-team4-lyamtsev` выполнена 7 декабря 2026 года через локальный YC CLI с `17:28:38.714 UTC` по `17:29:27.521 UTC` (интервал 48,807 с).
- Все 38 объектов загружены в класс `STANDARD` с прямыми слешами в ключах, после чего скачаны обратно для полной проверки.
- Побайтовая сверка всех 38 скачанных файлов, 37 записей в `metadata/checksums.sha256` и ссылок в скачанных Markdown-документах показала `0` расхождений и `0` битых ссылок.
- Скачанный архив `models/logistic-regression-v1.zip` распакован во временный каталог WSL2 и проверен командой `python -m flight_predict.portable check` на Spark 4.1.4: подтверждён статус `PASS` по 38 файлам, размер модели 6 268 байт, совпадение пяти контрольных прогнозов с максимальным отклонением `0.0` (при допуске `1e-9`) и отклонение трёх некорректных входов.
- Дополнительно 8 декабря 2026 года модель восстановлена из скачанного архива и дважды проверена в [Yandex DataSphere](datasphere.md) со статусом `PASS`.

Подробные результаты сведены в [отчёте проверки бакета](storage-verification.json) и [журнале публикации](storage-execution-log.txt).

## Расходы и инвентаризация ресурсов

В Yandex Object Storage расчёты ведутся в двоичных единицах, где `1 ГБ = 2^30 байт = 1 073 741 824 байт` (`1 ГиБ`), согласно [официальной документации тарифов Object Storage](https://yandex.cloud/ru/docs/storage/pricing) (для облачных вычислений также учтены [тарифы Yandex DataSphere](https://yandex.cloud/ru/docs/datasphere/pricing)). Занимаемый объём составляет `2 767 751` байт (`2,64 МиБ` или `0,002578 ГиБ`), число операций загрузки и обратной скачки не превышает ~40 `PUT`/`LIST` и ~40 `GET`/`LIST`, а исходящий трафик обратной скачки составляет `0,002578 ГиБ`.

Все показатели укладываются в ежемесячный бесплатный лимит для класса `STANDARD` в регионе `ru-central1` (1 ГиБ хранения, 10 000 операций `PUT`/`LIST`, 100 000 операций `GET`/`HEAD` и 100 ГиБ исходящего трафика в месяц). При наличии неизрасходованного бесплатного лимита на уровне всего университетского платёжного аккаунта расчётная стоимость хранения и проверок равна `0,00` руб. Так как бесплатный лимит распределяется на весь платёжный аккаунт, а доступ к нему отсутствует, нулевые начисления имеют условный расчётный характер. По официальным ставкам без учёта бесплатного лимита (`2,1708` руб/ГиБ в месяц, `0,5184` руб за 1 000 PUT, `0,4212` руб за 10 000 GET) номинальная стоимость хранения составляет около `0,0056` руб/мес (`~0,00019` руб/сутки). Подробности приведены в [оценке стоимости хранения](storage-cost-estimate.json).

Учётная запись студента не имеет доступа к детализации университетского биллинга (при переходе в Billing интерфейс переключается на личную организацию, а личный платёжный аккаунт не использовался), поэтому фактические начисления не отражены.

До запуска DataSphere инвентаризация каталога `team-4` через YC CLI подтвердила отсутствие лишних ресурсов (`compute instance`: 0, `compute disk`: 0, `dataproc cluster`: 0, `managed-spark cluster`: 0, `iam service-account`: 0). После контрольных проверок в DataSphere остановка ВМ подтверждена интерфейсом консоли, а актуальная сводка зафиксирована в [реестре облачных ресурсов](resource-inventory.json).

## Восстановление модели из бакета

Команды предполагают запуск из корня клонированного репозитория FlightPredict. Подкаталог `./flightpredict-bucket` используется только для скачивания и локальной проверки контрольных сумм.

Скачивание, проверка контрольных сумм и распаковка архива:

~~~bash
yc --profile flightpredict-urfu storage s3 cp --recursive s3://flightpredict-team4-lyamtsev/ ./flightpredict-bucket/
(cd ./flightpredict-bucket && sha256sum -c metadata/checksums.sha256)
mkdir -p ./extracted-bundle
unzip ./flightpredict-bucket/models/logistic-regression-v1.zip -d ./extracted-bundle
~~~

1. **Автономная проверка восстановленного пакета** (достаточно только распакованного архива и доверенных контрольных сумм [trusted-release.json](../../configs/trusted-release.json)):

~~~bash
python -m flight_predict.portable check ./extracted-bundle \
  --trusted-checkpoint configs/trusted-release.json
~~~

2. **Сверка с локальными артефактами исходного релиза** (требует наличия в рабочей копии локальных каталогов `artifacts/models/lr/model/`, `artifacts/releases/fp007-v1/` и `docs/model-evaluation/test_metrics.json`):

~~~bash
python -m flight_predict.portable check ./extracted-bundle \
  --trusted-checkpoint configs/trusted-release.json \
  --reference-root .
~~~

## Скриншоты для учебного отчёта

1. Список бакетов каталога `team-4` с видимым именем `flightpredict-team4-lyamtsev`, классом `STANDARD`, квотой `1 ГиБ` и занятостью.
2. Корневое содержимое бакета `flightpredict-team4-lyamtsev` с видимыми каталогами и файлом `README.md`.
3. Содержимое каталогов `models/` и `metadata/` с размером `logistic-regression-v1.zip` (`31 916` байт).
4. Настройки доступа и версионирования бакета (анонимный доступ отключён, версионирование отключено).
5. Подтверждение выполненных запусков и остановки ВМ в интерфейсе Yandex DataSphere.
