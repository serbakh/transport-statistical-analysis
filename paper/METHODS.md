# Відтворення розрахунків та структура даних

Запуск із кореня репозиторію. Використано Python 3.12 та версії пакетів із requirements.txt. Збережені прогони дозволяють відтворити весь аналіз без інших репозиторіїв. Для автоматичних перевірок слід використовувати звичайний режим Python з увімкненими assert.

~~~sh
python -m pip install -r requirements.txt
python src/paper_train.py
python src/paper_score.py
python src/paper_verify.py
python src/paper_figures.py
~~~

Перша команда розрахунку перенавчає RF. Друга вимірює похибки та порівнює рішення. Третя перевіряє вибір техніки, виявляє розбіжності з первинними результатами і формує дані графіків. Четверта створює PNG 600 dpi та векторні SVG. Скрипти записують результати лише в paper. Для паралельного навчання використовуються сім процесів. Незначні відмінності останніх десяткових знаків можливі в різних середовищах.

## Збережені вихідні масиви

| Файл у репозиторії | Призначення |
|---|---|
| [grid.csv](../data/source/grid.csv) | 1836 сценаріїв. Порядок визначає вкладені поділи |
| [daily_runs.csv](../data/source/daily_runs.csv) | Добове навчання за зернами 1000–1009 |
| [runs.csv](../results/reserve/runs.csv) | 10 000 контрольних прогонів для перевірки запасів |
| [physical_runs.csv](../data/source/physical_runs.csv) | Рівномірне навчання 1000–1009 та перевірка точності 10000–10004 |
| [batch_control.csv](../data/source/batch_control.csv) | Перевірка рішень повної партії на 81000–81099 |
| [training.csv](../results/distributions/training.csv) | Трикутні та логнормальні навчальні серії 1000–1009 |
| [grid_control.csv](../results/augmentation/grid_control.csv) | Логнормальна перевірка прогнозів за зернами 82000–82009 |
| [control.csv](../results/distributions/control.csv) та [extra_control.csv](../results/augmentation/extra_control.csv) | Логнормальна перевірка рішень на 81000–81099 |
| [Первинна серія порівнянь](../results/full_reference/summary.csv) | Поправки за 30 перевірками. Для повторення серії використати python src/full_reference.py |
| [Походження даних](../data/source/README.md) | Початкові версії симуляторів |

Вихідні серії не змінюємо. Для звіряння також потрібні [початкові рішення](../results/full_batch/choices.csv) та [підсумки добового контролю](../results/reserve/summary.csv).

## Як читати таблиці у data

Числові поля CSV використовують десяткову крапку. Роздільник полів — кома. Витрати наведено в гривнях на партію, час у годинах, масу в тоннах. Частки accuracy і balanced_accuracy подано в межах від 0 до 1. Поля із закінченням _pct містять відсотки.

- [daily_choices](data/daily_choices.csv) містить по 12 рішень для кожної з 12 пар плану й запасу. [daily_summary](data/daily_summary.csv) подає невиконання та найбільшу частоту за окремих умов.
- [batch_predictions](data/batch_predictions.csv) містить 91 набір прогнозів. known позначає належність до навчальної сітки. [accuracy_splits](data/accuracy_splits.csv) і [accuracy](data/accuracy.csv) містять MAE, R², точність класифікації та кількість пропущених порушень. Для скорочених вибірок підсумкові показники усереднено за поділами.
- [batch_choices](data/batch_choices.csv) розділяє оцінки до вибору cost та контрольні середні actual_cost. [batch_splits](data/batch_splits.csv) містить 91 підсумок RF. [batch_summary](data/batch_summary.csv) та [batch_overview](data/batch_overview.csv) порівнюють RF з повним прямим відбором. delta дорівнює витратам RF мінус витрати бази. same означає збіг конфігурацій. risk рахує рекомендації з принаймні одним порушенням. failed_runs рахує окремі перевірки з порушеннями. Імовірність невиконання та частка рекомендацій із порушеннями є різними характеристиками.
- [multiplicity](data/multiplicity.csv) містить обидва варіанти поправок. [conditions](data/conditions.csv) розподіляє результати за зовнішнім навантаженням вагової й граничною дорожньою затримкою.
- [history](data/history.csv) містить умовну історію. Функція familiar у paper_train.py відбирає 10–13 самоскидів, 2–3 механізми й 2–3 точки розвантаження. Усі 192 сценарії мають по 10 прогонів. Решту 1644 сценаріїв додає функція history у paper_train.py. [history_predictions](data/history_predictions.csv) містить чотири набори прогнозів. [history_metrics](data/history_metrics.csv) розділяє всю сітку, знайомі й нові варіанти. [scatter](data/scatter.csv) і [history_by_condition](data/history_by_condition.csv) містять координати для графіків.
- [history_choices](data/history_choices.csv) та [history_summary](data/history_summary.csv) порівнюють рішення. familiar означає 16 знайомих складів, all означає всі 153 з пріоритетом меншої кількості техніки, prefer_known означає всі 153 з пріоритетом знайомого складу за однакових оцінок. Поріг рівності становить 0,000001 грн. ties у деталізації рахує варіанти з мінімальною оцінкою, у зведенні рахує умови, за яких таких варіантів кілька.

### Додаткова перевірка

Після основних розрахунків команда `python src/compare_history16.py` окремо відтворює попередній варіант із чотирма складами й порівнює його з поточним. Результати зберігаються в `results/history16`. У [таблиці похибок](../results/history16/metrics.csv) група common137 охоплює 137 складів поза обома історіями, added12 охоплює 12 доданих складів. Ця перевірка не змінює основні дані статті.
