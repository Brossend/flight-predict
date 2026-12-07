# FlightPredict Dashboard

Команды выполняются из корня репозитория в Ubuntu WSL2.

~~~bash
bash scripts/setup-wsl.sh
runtime_dir=${FLIGHT_PREDICT_RUNTIME:-"$HOME/.local/share/flight-predict"}
"$runtime_dir/uv-0.13.7/uv" pip install --python "$runtime_dir/.venv/bin/python" \
  --constraint requirements.txt -r dashboard/requirements.txt
bash scripts/dashboard-wsl.sh
~~~

Откройте [http://127.0.0.1:8501](http://127.0.0.1:8501). Тема и лимит загрузки находятся в проектном файле `.streamlit/config.toml`. Остановка - Ctrl+C в терминале запуска.

Обзор, исторические графики, качество и мониторинг читают компактные отчёты из репозитория. Для прогноза восстановите из проверенной локальной копии принятый манифест `artifacts/releases/fp007-v1/release_manifest.json`, каталог `artifacts/models/lr/` вместе с `experiment.json` и каталог `data/processed/ml_ready/_preprocessor/`. Проверка требует точного совпадения отпечатков признаков и зафиксированного релиза. Полные массивы Silver и Gold для аналитики и прогноза не требуются.

Пример пакетного CSV доступен во вкладке «Пакетный CSV». Кодировка UTF-8, разделитель - запятая, максимальный объём - 5 МиБ и 1 000 записей. Заголовок:

~~~csv
FlightDate,Reporting_Airline,Origin,Dest,CRSDepTime,CRSArrTime,Distance,CRSElapsedTime
2024-07-12,AA,JFK,LAX,0800,1115,2475,375
~~~

Длительность можно оставить пустой. Номер записи в результате отсчитывается с единицы после заголовка. Описание экранов и ограничений приведено в техническом отчёте. [Аналитический дашборд](../docs/FP-009.md)

## Браузерная проверка

Установите дополнительные зависимости и Chromium Playwright. В Ubuntu могут потребоваться системные библиотеки Chromium.

```bash
"$runtime_dir/uv-0.13.7/uv" pip install --python "$runtime_dir/.venv/bin/python" \
  --constraint requirements.txt -r dashboard/requirements-test.txt
"$runtime_dir/.venv/bin/python" -m playwright install chromium
```

Для замера холодного запуска используйте свободный порт 8501 и запустите сервер и проверку в новой сессии Bash из корня проекта. Для прогноза нужны локальные файлы рабочей модели. По умолчанию отчёты повторной проверки сохраняются в `docs/fp-011/regression/`, чтобы не перезаписывать исторические данные в `docs/fp-009/`. Для изменения каталогов используйте `--output-dir` и `--screenshots-dir`.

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
  --output-dir docs/fp-011/regression \
  --screenshots-dir docs/fp-009/screenshots
```
