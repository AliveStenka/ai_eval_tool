# llm-evals-benchmark

Замер качества, latency и стоимости LLM на задачах Mobile Unit до того, как модель попадёт в production.

## Зачем считать tokens и мерить качество

Модель в проде вызывается на каждом тикете игрока, ревью фрагмента Unity и генерации баланса. Счёт приходит за input/output tokens, а не за «лучшую модель в обзоре». Разница между `gpt-4o` и `gpt-4o-mini` на коротком контексте — около 17× по прайсу ($2.50/$10.00 против $0.15/$0.60 за 1M tokens). Для потока фидбека это разные бюджеты при одной и той же схеме ответа.

Точность тоже нельзя брать из общего leaderboard. Здесь нужны три узких навыка: извлечь JSON из сырого отзыва, найти логический баг в коротком C#, собрать конфиг баланса в жёстких границах. Дешёвая модель, которая стабильно проходит JSON Schema, выгоднее флагмана. Флагман оправдан там, где дешёвая теряет bug id или проваливает rubric. Этот репозиторий гоняет один и тот же `dataset.json` через несколько provider и сводит accuracy, latency и USD в одну таблицу.

## Архитектура

```mermaid
flowchart LR
  dataset["dataset.json"] --> runner["run_eval.py"]
  env[".env"] --> providers["providers.py"]
  runner --> providers
  runner --> evaluators["evaluators.py"]
  providers --> pricing["pricing.py"]
  runner --> log["results/latest_run.json"]
  runner --> table["Rich-таблица"]
```

| Модуль | Роль |
|---|---|
| `dataset.json` | 10 задач: feedback → JSON, баги Unity, конфиги баланса. У каждой есть `eval_type`. |
| `providers.py` | `BaseProvider` для OpenAI, Anthropic и OpenAI-compatible endpoint (Ollama / vLLM). На вызове: `latency_sec` через `perf_counter`, tokens из usage, `cost_usd`. Timeout и 429 уходят в exponential backoff и не роняют прогон. |
| `pricing.py` | USD за 1M input/output tokens. |
| `evaluators.py` | `json_validator` (0 или 1 по JSON Schema), `substring_check` (есть ли ожидаемая строка), `llm_as_a_judge` (0.0–1.0 по rubric, модель из `JUDGE_MODEL`). |
| `run_eval.py` | Все задачи × выбранные модели, таблица в консоли, полный лог в `results/latest_run.json`. |

Ключи читаются только из `.env`.

## Запуск

Нужен Python 3.11+. Перед третьей командой впишите ключи в `.env`.

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt
copy .env.example .env
python run_eval.py
```

Список моделей — `BENCHMARK_MODELS`, судья — `JUDGE_MODEL` (по умолчанию `gpt-4o-mini`). Свой набор: `python run_eval.py --models gpt-4o-mini,claude-3-5-haiku`.

## Замер и выбор модели для Mobile Unit

`results/latest_run.json` в этом дереве нет: прогон ходит в API и без ключей не выполнялся. Подставлять сюда accuracy, latency или Quality/Price было бы выдуманным замером. После третьей команды консоль печатает таблицу с колонками «Модель», «Средняя точность %», «Средняя задержка сек», «Итоговая цена $», «Соотношение Quality/Price». Те же агрегаты лежат в `summaries`, каждый ответ — в `runs` (`task_id`, `category`, `score`, `latency_sec`, `cost_usd`, `judge_cost_usd`).

Quality/Price в отчёте — средняя точность от 0 до 1, делённая на сумму `cost_usd` ответов самой модели. Стоимость судьи в эту колонку не входит.

Пока нет лога, опора — только прайс `pricing.py` (стандартный тариф, короткий контекст, сверено 2026-12-08). Это не результат бенчмарка.

| Модель | Input, $ / 1M | Output, $ / 1M |
|---|---:|---:|
| `gpt-4o-mini` | 0.15 | 0.60 |
| `claude-3-5-haiku` | 0.80 | 4.00 |
| `gpt-4o` | 2.50 | 10.00 |
| `claude-3-5-sonnet` | 3.00 | 15.00 |

Как читать первый настоящий прогон:

- Извлечение фидбека и конфиги баланса (`player_feedback_extraction`, `game_balance_config`, в основном `json_schema`) гоняйте сначала на `gpt-4o-mini`. Если accuracy на этих `category` держится рядом с флагманом, в Mobile Unit на поток оставляйте mini: прайс ниже примерно в 17 раз.
- Баги Unity смотрите отдельным срезом `runs`, где `category` равен `unity_logic_bugs`, а не средней по всем 10 задачам. Если mini теряет строку `BUG:` или судья режет rubric на двойном начислении IAP, этот путь переносите на `gpt-4o`. Ошибка в награде или кулдауне дороже пачки tokens.
- `claude-3-5-haiku` — запасной дешёвый provider, если стек уже на Anthropic. По прайсу он дороже mini и заметно дешевле `claude-3-5-sonnet`. Sonnet подключайте точечно, когда haiku проседает на том же срезе багов. Id Claude 3.5 на API Anthropic уже сняты; в `pricing.py` лежат последние опубликованные ставки, для рабочего прогона подставьте актуальные id в `BENCHMARK_MODELS`.
