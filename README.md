# Статистичний аналіз ресурсних рішень у транспортно-експедиторських процесах

Репозиторій містить копії результатів імітаційних експериментів для підготовки розділу колективної монографії. Усі дані синтетичні.

| Серія | Зміст |
|---|---|
| [daily_series](data/source/experiments/daily_series/) | 15 серій по 1836 сценаріїв, порівняння однієї та десяти навчальних серій |
| [daily_reserve](data/source/experiments/daily_reserve/) | Перевірка добових рекомендацій за запасу від 0 до 5 % |
| [method_comparison](data/source/experiments/method_comparison/) | Порівняння регресійних моделей і прямого відбору |
| [repeated_cost](data/source/experiments/repeated_cost/) | 30 вибірок по 75 % сценаріїв, витрати на перевалку 10 000 т |
| [budget_cost](data/source/experiments/budget_cost/) | Вкладені вибірки обсягом 25, 50 і 75 % |
| [margin_cost](data/source/experiments/margin_cost/) | Надійність та витрати за запасу 5, 7, 10 і 15 % |

## Походження даних

Перші 33 файли скопійовано без змін із [transport-digital-twin, гілка research/loader-impact, коміт a8554cb](https://github.com/serbakh/transport-digital-twin/tree/a8554cb3bd2822f0ac82e403595dc5eb22410635/experiments). Для оцінювання витрат використано [економічну модель, коміт 40dfd5b](https://github.com/serbakh/transport-economic-optimization/tree/40dfd5b495b2d70c0f96c6b182d1859b9b7992a5). Ще п’ять файлів daily_series, [код експериментів](data/source/src/analysis/), вихідну добову модель та [рисунок про запас](data/source/figures/daily_reserve.png) перенесено з [bcea978](https://github.com/serbakh/transport-digital-twin/tree/bcea978). Попередні статистичні результати не перераховували.

Для відтворення архівних експериментів виконуйте команди з описів серій в окремій копії каталогу `data/source`. Скрипти можуть перезаписати вихідні таблиці. Для розрахунків вартості потрібен також код економічної моделі за посиланням вище. Для завантаження збереженого лісу у repeat_daily потрібен scikit-learn 1.9.0, для daily_series використано 1.7.0. Контрольні суми містить [SHA256SUMS](SHA256SUMS).

## Як об’єднувати дані

Для аналізу перевалки партії використовуйте разом repeated_cost/runs.csv, budget_cost/additional_runs.csv та margin_cost/additional_runs.csv. Разом це 38 200 прогонів. Ключ прогону складається з трьох параметрів ресурсів, двох зовнішніх умов та seed. Добові симуляції з перших двох серій аналізуйте окремо.

Одні й ті самі контрольні результати використано для різних рекомендацій. Вибірки частково перетинаються. Під час порівняння зберігайте відповідність поділів, умов, планів і контрольних зерен. Результати для запасу 5 % повторюються у зведених таблицях кількох серій.

[Описова статистика, таблиці та графік](results/descriptive/README.md)

[Порівняння добового відбору та вибору на повну партію](results/full_batch/README.md)

[Статистична перевірка витрат і надійності](results/inference/README.md)

[Чутливість до розподілів тривалості операцій](results/distributions/README.md)

[Рисунки до монографії та підписи](results/monograph/README.md)
