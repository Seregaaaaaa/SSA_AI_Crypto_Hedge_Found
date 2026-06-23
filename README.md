# AI Crypto Hedge Fund — MVP

> **Если ты открыл это в новом чате — начни отсюда.** Это индекс и текущее
> состояние проекта.

Учебное задание: концепт + MVP AI-агентной системы крипто-трейдинга и
риск-менеджмента (Part 1 — презентация-концепт; Part 2 — код в одном `.ipynb`
+ модули).

**Честная рамка.** MVP — это **long-only кросс-секционный альфа-тилт, НЕ
market-neutral.** Полная L/S beta-neutral версия (с фандингом и RL-исполнением) —
концепт Part 1 и описанные расширения. Лейблы держим честными.

---

## Карта документов

| Файл | Что это | Когда читать |
|---|---|---|
| **`README.md`** | этот файл: вход, состояние, как запустить | первым |
| **`CONCEPT.md`** | Part 1 — концепт со всеми тонкостями (4 секции + мультиагентный контур) | для презентации и понимания «почему» |
| **`SPEC.md`** | замороженные параметры MVP + ограничения — **контролирующий документ** | перед кодом; источник всех чисел |
| **`BUILD.md`** | как собирать Уровни 1–5: техники, план, DoD, грабли | при написании кода |

Правило: если что-то расходится — **прав `SPEC.md`**.

---

## Что сделано (Part 2 — все 5 уровней)

```
src/
  data/      universe.py · loader.py · download.py · synthetic.py · features.py
  backtest/  engine.py · metrics.py · significance.py · baseline.py · walkforward.py
  portfolio/ weights.py · markowitz.py · scheduler.py · risk.py
  agents/    contract.py · quant.py · regime.py · supervisor.py · aggregator.py
  models/    arima.py
notebooks/   _build_main_report.py  →  Main_Report.ipynb
data/        prices.parquet         (120 монет × 1095 дней, 4.7 MB)
checks.py · pyproject.toml
```

| Уровень | Реализация | Где |
|---|---|---|
| L1 SMA baseline (BTC) | SMA(20/50) кроссовер | `src/backtest/baseline.py` |
| L2 BTC + ML/econometric/AI-агент | LightGBM + ARIMA + walk-forward + Pydantic `AgentOutput` | `src/agents/quant.py`, `src/models/arima.py`, `src/backtest/walkforward.py` |
| L3 Cross-section 5–7 монет + Markowitz сравнение | Pooled LightGBM ranking, top-k inverse-vol, naive MV vs Ledoit-Wolf vs robust-IV | `src/portfolio/{weights,markowitz,scheduler}.py` |
| L4 Dynamic rebalance | deadband + vol-targeting; **validation-based** выбор | `src/portfolio/risk.py` |
| L5 ≥100 пар + агенты + dead-coin demo | RegimeAgent, Supervisor (с калибровкой!), Aggregator, ablation | `src/agents/*.py` |

---

## Данные (`data/prices.parquet`)

Дневные OHLCV за **2021-01-01 .. 2023-12-31**, 120 монет.

- **Источник:** Yahoo Finance через `src/data/download.py` (без ключей, без оплаты).
  Скачано в этой сессии: 120 из 121 запрошенных тикеров (MIOTA — пропуск).
- **Включает LUNA + FTT** (для dead-coin demo §5.1):
  LUNA обрывается 2022-05-11 (естественный делистинг), FTT торгуется тонко после ноября 2022.
- **Загрузчик** (`src/data/loader.py`) автоматически берёт реальный parquet,
  при его отсутствии fall-back на синтетику (баннер `SYNTHETIC — pipeline validation only`).
- **Очистка**: при загрузке отбрасываются строки `close ≤ 0` (Yahoo иногда
  отдаёт 0 на launch-датах) → ловится 1107 таких строк. Лечит баг
  `0 × inf = NaN`, который без guard-а тихо отравил бы всю backtest-цепочку.

### Если хочешь перекачать или расширить:

```bash
python -m src.data.download
# редактируй YF_TICKER в src/data/download.py чтобы добавить тикеры
```

---

## Воспроизводимый прогон

```bash
# 1. окружение
uv venv && source .venv/bin/activate
uv pip install -e .

# 2. (опционально) свежие реальные данные — иначе работает на parquet из репо
python -m src.data.download

# 3. лёгкие проверки здравого смысла (5 ассертов, ~10 секунд)
python checks.py

# 4. ноутбук сверху донизу (~5 минут в FAST-режиме)
python notebooks/_build_main_report.py            # ребилд из исходника-генератора
jupyter nbconvert --to notebook --execute --inplace notebooks/Main_Report.ipynb
# или открыть в jupyter lab и Run All:
jupyter lab notebooks/Main_Report.ipynb
```

### Проверки (`checks.py`)

ТЗ просит «reproducible tests» = воспроизводимые бэктесты, не unit-фреймворк.
5 ассертов покрывают тихие провалы:

1. сдвиг сигнала +1 бар не делает стратегию лучше → нет look-ahead;
2. вес мёртвой монеты после делистинга = 0 (engine.liquidity_mask);
3. Σ весов ∈ [0, 1] (cash-буфер), нет NaN;
4. Sharpe на ручном примере сходится с формулой;
5. два прогона с одним сидом дают идентичные returns.

---

## Текущие реальные числа (REAL data, 120 coins, 2021–2023)

> **Holdout 2023-H2 трогался один раз — для финального отчёта.** Никаких
> ретроактивных правок после взгляда на holdout. (SPEC §2.1)

### L2 holdout (BTC, one-shot)

| Strategy | Sharpe | CI 95% | p(Sharpe≤0) |
|---|---|---|---|
| SMA 20/50 | 2.38 | [-0.36, 4.92] | 0.04 |
| Buy & Hold BTC | 1.89 | [-0.88, 4.81] | 0.09 |
| ARIMA | 1.89 | [-0.88, 4.81] | 0.09 |
| **QuantAgent (LGBM)** | **-1.01** | [-2.88, 1.30] | 0.82 |

Permutation rank-IC (LGBM): `IC=-0.010, p=0.87`. **Кросс-секционного эджа нет.**
ARIMA-форкаст всегда положительный → стратегия идентична B&H. Сильный H2-2023 —
просто восстановление BTC, не сигнал.

### L3 (cross-section, 7 монет) — bait-and-switch виден

| Method | Sharpe | HHI (концентрация) |
|---|---|---|
| inv_vol | 0.39 | 0.27 |
| equal | 0.42 | 0.25 |
| **naive_mv** | **0.21** | **0.45** |
| lw_mv | 0.41 | 0.39 |
| robust_iv | 0.39 | 0.27 |

Naive sample-cov MV **и концентрируется сильнее** (HHI 0.45 vs 0.27), **и хуже
по Sharpe** (0.21 vs 0.39). Это и есть нарратив SPEC §5/BUILD §L3.
Permutation rank-IC: `IC=-0.044, p=0.17` — кросс-секционно тоже не значимо.

### L4 dynamic rebalance (validation 2023-Q2 → holdout one-shot)

Winner from validation: `no-vt, no-db` (5 кандидатов).
Holdout: **Sharpe 2.63**, ROI 62%, MaxDD -20%; 95% CI `[-1.02, 5.36]`,
p(Sharpe≤0)=0.08, **deflated Sharpe = 0.75**.

### L5 ablation + Supervisor калибровка (120 пар)

Лестница `KillSwitchLadder` калибрована на validation 2023-Q2 из 5 кандидатов
(lenient/moderate/spec-default/strict/no-supervisor); winner = **`moderate`**:
`(-12%, 5d), (-18%, 10d), (-25%, 20d)`.

| Strategy | ROI | Sharpe | MaxDD | AvgExposure |
|---|---|---|---|---|
| A: quant only | -59% | 0.003 | **-81%** | 0.91 |
| B: +regime gating | -55% | -0.05 | -80% | 0.85 |
| **C: +supervisor (moderate, calibrated)** | **-13%** | -0.03 | **-45%** | 0.14 |

Supervisor режет MaxDD на 36 п.п. (с -81% до -45%) и теряет в 4× меньше ROI;
кэш-доля ~86% во время бер-2022 — это и есть «детерминированный тормоз»
SPEC §5.1.

> Важное техническое решение: supervisor вычисляет drawdown от **trailing 90-day
> peak**, а не от all-time cummax. На многолетнем бэктесте с -77% драуддауном
> 2022 года all-time peak становится «одностронней ловушкой» (стратегия не
> может выйти из кэша до возврата к 2021 peak). Rolling 90d отражает реальную
> ops-семантику стопа: реагируем на свежий риск.

### Dead-coin demo

LUNA-окно (30 дней после коллапса 2022-05-09): MaxDD без риск-слоя -9.3%,
с риск-слоем 0.0%.

> Сцена нарратива (SPEC §5.1): модель **могла** держать LUNA — в этом и
> смысл, что тормоз детерминированный. Liquidity-mask занулил позицию при
> volume → 0, supervisor добавил страховку поверх.

---

## Развилки, оставленные за пользователем (`DECISION NEEDED`)

1. **RegimeAgent percentile** = 0.70 → "stress" составляет 38/1094 дней (3.5%).
   Снизь до 0.50–0.60 если хочешь, чтобы gating чаще менял экспозицию.
2. **L2 ARIMA(2,0,1)** + наша long-flat правила → ARIMA-форкаст почти всегда
   положительный → стратегия идентична B&H. SPEC говорит «осознанно слабый
   компаратор» — не критично.
3. **`COMP` обрывается 2022-01-15**, `MIOTA` отсутствует на Yahoo. liquidity
   mask отрабатывает, но для чистоты можно убрать из универсума или подкачать
   из Binance dumps.
4. **LightGBM hypers** — выбраны конкретные точки внутри диапазонов SPEC §3.4.
   `src/data/universe.py:LGBM_PARAMS`.

---

## Sentiment-агент (опциональный 4-й слой)

`MockSentimentAgent` — офлайн-разметка новостей через Together AI (Qwen3.5-9B).
ТЗ не требует, но я подцепил для демонстрации мульти-агентной интеграции.

```bash
# 1. сгенерировать синтетический корпус (детерминированный, 27k заголовков)
python -m src.data.sentiment_corpus

# 2. разметить через LLM (~17 минут, ~$0.25 в Together при batch=30, conc=8)
python -m src.data.sentiment_label

# 3. ноутбук автоматически подхватит data/sentiment_labels.parquet
#    и добавит "D — +sentiment" строку в L5 ablation
```

Ключ Together API кладётся в `.env` как `TOGETHER_API_KEY=tgp_...`.

**Анти-утечка** (SPEC §7.1):
- метки строятся из ТЕКСТА заголовка, модель не видит forward-returns;
- `chat_template_kwargs.enable_thinking: false` — иначе Qwen3 жжёт токены на
  reasoning (без флага: ~0.5K out per call, с флагом: 7-30 out);
- `merge_asof(backward)` + `shift(1)` в агенте, плюс 1-bar lag по дате.

**Стоимость по факту**: 27k заголовков, ~898 батчей × 30, тратится 606K
input + 580K output токенов = **$0.248**. Это в пределах сценария 2 из
обсуждения.

> Синтетический корпус ≠ реальный sentiment-эдж. Распределение заголовков по
> монетам неравномерно (мейджоры получают больше) → возможный coin-selector
> bias, который ablation-таблица может ошибочно прочитать как альфу.
> Полноценный sentiment-сигнал требует real-news корпуса (CryptoPanic / News
> API / Twitter dump) — отдельная работа.

## Чего НЕ требует ТЗ, но люди часто путают

- **Sentiment / LLM-агент** — в PDF только в разделе **Project Future**.
  Реализован выше как опциональный extra; основной MVP (Уровни 1–4) от него
  не зависит.
- **Live trading / API бирж** — Project Future.
- **Telegram bot** — Project Future.

---

## Упрощения MVP (держать в презентации)

| Упрощение | Полная версия (Part 1) | Почему |
|---|---|---|
| Long-only (top-k + кэш) | L/S beta-neutral | Фандинг шортов в буллран съедает альфу |
| Нет RL | RL-агент исполнения | Оверкилл; переобучается на нестационарных данных |
| Детерминированный deadband | RL/ML тайминг | Разделение «сигнал предсказывает, исполнение детерминировано» |
| Sentiment опционален | Async LLM + Pydantic | Воспроизводимость без ключей |
| ~120 today-liquid монет | Point-in-time вселенная | PIT вне рамок MVP (survivorship — заявленное ограничение) |
| Дневной таймфрейм | Любой | Объём данных, недельный горизонт, микрошум |
| Без слиппеджа | Модель слиппеджа | Дневки/ликвид — осознанно опущено |
| Без резидуализации таргета | Beta-residualized таргет | Инструмент L/S; MVP long-бета по построению |

---

## Что осталось вне кода

1. **Part 1 deck** (≤10 слайдов + блок-схема архитектуры с 6 модулями ТЗ).
   Контент в `CONCEPT.md` — переносится в слайды.
2. **Публичный repo** (GitHub/GitLab) — push сам.
3. **Dockerfile** — ТЗ говорит «is a plus», необязательно.
