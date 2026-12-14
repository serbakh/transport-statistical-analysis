# Походження синтетичних даних

Добові серії та код імітації походять із [transport-digital-twin, bcea978](https://github.com/serbakh/transport-digital-twin/tree/bcea978). Для сітки збережено лише п’ять вхідних ознак у вихідному порядку. Відтворення 15 серій у робочій копії перезаписує daily_runs.csv.

```sh
python data/source/src/analysis/generate_daily_series.py
```

Для відтворення й перевірки 10 000 добових контрольних прогонів за збереженими seed виконайте `python data/source/src/analysis/repeat_daily.py`.

Дані physical_runs.csv та симулятор повної партії взято з [transport-economic-optimization, 40dfd5b](https://github.com/serbakh/transport-economic-optimization/tree/40dfd5b495b2d70c0f96c6b182d1859b9b7992a5). Спільна таблиця batch_control.csv містить унікальні контрольні спостереження за ключем із п’яти параметрів та seed. Для повторної генерації виконайте `python src/check_batch.py ../transport-economic-optimization` в окремій копії без batch_control.csv. Скрипт доповнює відсутні конфігурації за збереженими рекомендаціями.
