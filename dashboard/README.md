# Аналитический интерфейс FlightPredict

Приведённые команды выполняются из корня репозитория в среде Ubuntu под управлением WSL2.

~~~bash
bash scripts/setup-wsl.sh
runtime_dir=${FLIGHT_PREDICT_RUNTIME:-"$HOME/.local/share/flight-predict"}
"$runtime_dir/uv-0.13.7/uv" pip install --python "$runtime_dir/.venv/bin/python" \
  --constraint requirements.txt -r dashboard/requirements.txt
bash scripts/dashboard-wsl.sh
~~~

После запуска веб-интерфейс доступен по адресу [http://127.0.0.1:8501](http://127.0.0.1:8501). Настройки темы и лимит загрузки заданы в файле `.streamlit/config.toml`. Для остановки сервера используйте сочетание клавиш Ctrl+C в терминале.

Разделы обзора, исторической аналитики, качества моделей и мониторинга считывают компактные агрегаты из репозитория. Для работы раздела прогнозирования необходимо восстановить из локальной копии итоговый манифест `artifacts/releases/fp007-v1/release_manifest.json`, каталог модели `artifacts/models/lr/` вместе с `experiment.json` и каталог препроцессора `data/processed/ml_ready/_preprocessor/`. При загрузке проверяется точное совпадение контрольных отпечатков признаков и итоговой модели. Полные массивы слоёв Silver и Gold для работы интерфейса не требуются.

Пример корректного CSV-файла можно скачать прямо на вкладке «Пакетный CSV». Ожидается кодировка UTF-8 с запятой в качестве разделителя. Максимальный объём файла ограничен 5 МиБ и 1 000 записей. Формат заголовка и пример строки показаны ниже.

~~~csv
FlightDate,Reporting_Airline,Origin,Dest,CRSDepTime,CRSArrTime,Distance,CRSElapsedTime
2024-07-12,AA,JFK,LAX,0800,1115,2475,375
~~~

Поле плановой длительности `CRSElapsedTime` можно оставлять пустым. Нумерация записей в результатах начинается с единицы для первой строки после заголовка. Подробное описание экранов и ограничений приведено в [отчёте об аналитическом дашборде](../docs/dashboard.md).

## Браузерная проверка

Для запуска браузерных тестов установите дополнительные тестовые зависимости и браузер Chromium через Playwright. В Ubuntu могут дополнительно потребоваться системные библиотеки для запуска Chromium.

```bash
"$runtime_dir/uv-0.13.7/uv" pip install --python "$runtime_dir/.venv/bin/python" \
  --constraint requirements.txt -r dashboard/requirements-test.txt
"$runtime_dir/.venv/bin/python" -m playwright install chromium
```

Для замера холодного старта освободите порт 8501 и запустите сервер и тестовый скрипт в новой сессии Bash из корня репозитория. Для проверки прогнозирования должны присутствовать локальные файлы итоговой модели. По умолчанию отчёты повторной проверки записываются в каталог `docs/reproducibility/regression/`, чтобы не заменять исходные экспериментальные замеры в `docs/dashboard/`. Нужные каталоги вывода задаются аргументами `--output-dir` и `--screenshots-dir`.

```bash
evidence_dir=$(mktemp -d)
date +%s.%N > "$evidence_dir/start"
bash scripts/dashboard-wsl.sh > "$evidence_dir/server.log" 2>&1 &
dashboard_pid=$!
trap 'kill "$dashboard_pid" 2>/dev/null || true' EXIT
echo "$dashboard_pid" > "$evidence_dir/server.pid"
until curl --fail --silent http://127.0.0.1:8501/_stcore/health > /dev/null; do
  kill -0 "$dashboard_pid" || exit 1
  sleep 0.1
done
date +%s.%N > "$evidence_dir/healthy"
PYTHONPATH=. "$runtime_dir/.venv/bin/python" scripts/check_dashboard_browser.py \
  --runtime-evidence "$evidence_dir" \
  --output-dir docs/reproducibility/regression \
  --screenshots-dir docs/dashboard/screenshots
```
