# Документация FlightPredict

FlightPredict оценивает риск задержки прибытия авиарейса на 15 минут и более по плановым характеристикам. Общее описание и быстрый старт приведены на [главной странице проекта](../README.md).

## Оглавление технических отчётов

### Инфраструктура и подготовка данных

- [Подготовка вычислительной среды](environment.md). Локальная среда WSL2, Java 17, Spark 4.1.4 и профиль ресурсов.
- [Получение исходных данных](data-acquisition.md). Загрузка и верификация 24 архивов BTS за 2023–2024 годы.
- [Исследовательский анализ данных](exploratory-analysis.md). Аудит качества данных, баланса классов и факторов задержек.
- [Обработка больших данных](data-processing.md). Нормализация слоя Silver v1, бенчмарки Parquet/Snappy и партиционирования.
- [Подготовка признаков](feature-engineering.md). Конвейер признаков Gold v1 и защита от утечки данных.

### Моделирование и оценка качества

- [Обучение моделей](model-training.md). Эксперименты Dummy, Logistic Regression и Gradient Boosted Trees.
- [Оценка качества модели](model-evaluation.md). Выбор рабочего порога на валидации и независимая оценка на тесте.

### Автоматизация, интерфейс и воспроизводимость

- [Автоматизация конвейера](pipeline.md). Граф зависимостей, централизованная конфигурация `Pipeline v1` и мониторинг.
- [Аналитический дашборд](dashboard.md). Веб-интерфейс Streamlit, локальный инференс и браузерная проверка.
- [Проверка воспроизводимости](reproducibility.md). Автономный переносимый пакет `Logistic Regression v1` и чистая среда.

## Облачное размещение и вспомогательные материалы

Комплект итоговой модели опубликован в бакете Yandex Object Storage `flightpredict-team4-lyamtsev` (`38` объектов, `2 767 751` байт, доступ только с авторизацией) с подтверждённым совпадением SHA-256 и успешным восстановлением модели. 8 декабря 2026 года выполнены два успешных контрольных запуска в Yandex DataSphere (`team-4`, `c1.4`, `ru-central1-d`, Spark `4.1.4`), после чего JupyterLab остановлен и вычислительные узлы освобождены.

- [Публикация в Yandex Object Storage](cloud/object-storage.md), [манифест бакета](cloud/storage-manifest.json), [отчёт проверки бакета](cloud/storage-verification.json), [оценка расходов хранения](cloud/storage-cost-estimate.json)
- [Проверка в Yandex DataSphere](cloud/datasphere.md), [облачные результаты проверки](cloud/datasphere-verification.json), [оценка затрат вычислений](cloud/datasphere-cost-estimate.json), [журнал проверки](cloud/datasphere-execution-log.txt), [выполненный облачный ноутбук](cloud/datasphere-notebook-executed.ipynb)
- [Реестр облачных ресурсов](cloud/resource-inventory.json), [журнал публикации в Object Storage](cloud/storage-execution-log.txt)
- [Восстановление переносимого пакета](reproducibility/restore.md)
- [Повторная проверка перед публикацией](reproducibility/regression/README.md)
- [Сводка ключевых показателей](reproducibility/project_summary.md)
- [Соответствие требованиям проекта](reproducibility/requirements_traceability.md)
- [Иллюстрации и материалы проекта](reproducibility/presentation_assets.md)
