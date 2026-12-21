# Запуск и сборка под Windows

Отдельная пошаговая инструкция для Windows. Если нужен запуск из исходников —
раздел 1. Если нужен готовый `.exe` — раздел 2. Если сборка уже есть — раздел 3.

Все команды ниже приведены для **cmd**. В PowerShell вместо `cd /d path`
используйте `Set-Location path`, а вместо `%ERRORLEVEL%` — `$LASTEXITCODE`.

```mermaid
flowchart TD
    A["Нужен запуск под Windows"] --> B{"Есть готовая сборка?"}
    B -- нет --> C["Python с python.org + tkinter"]
    C --> D["pip install -r requirements.txt"]
    D --> E["py -3 planner.py gui / CLI"]
    C --> F["build_windows.bat"]
    F --> G["dist/SalesPlanner + dist/SalesPlannerGUI"]
    B -- да --> H["Запустить exe из папки dist"]
    E --> I["data/ внутри проекта"]
    H --> J["%LOCALAPPDATA%/SalesPlanner/data"]
```

## Содержание

- [0. Что понадобится](#0-что-понадобится)
- [1. Запуск из исходников](#1-запуск-из-исходников)
- [2. Сборка `.exe`](#2-сборка-exe)
- [3. Запуск готовой сборки](#3-запуск-готовой-сборки)
- [4. Где хранятся данные](#4-где-хранятся-данные)
- [5. Ярлык на рабочем столе](#5-ярлык-на-рабочем-столе)
- [6. Проверка сборки](#6-проверка-сборки)
- [7. Обновление, резервные копии и сброс](#7-обновление-резервные-копии-и-сброс)
- [8. Тесты на Windows](#8-тесты-на-windows)
- [9. Частые проблемы](#9-частые-проблемы)
- [10. Ограничения и безопасность](#10-ограничения-и-безопасность)

---

## 0. Что понадобится

- Windows 10 или 11, 64-битная версия.
- Python 3.10+ с python.org: при установке отметьте `Add Python to PATH`
  и оставьте компонент `tkinter` включённым.
- `py` launcher (устанавливается вместе с Python с python.org).
- Свободное место для `onedir`-пакета: несколько сотен мегабайт.
- Для сборки `.exe` — интернет один раз, чтобы `pip` скачал `pyinstaller`.
  Во время работы приложение сеть не использует.
- Для установщика — NSIS 3+ (`makensis.exe`); нужен только при `build_all.bat`
  или `build_installer.bat`.

Проверка Python:

```cmd
py -3 --version
```

Ожидаемо: `Python 3.10.x` или новее.

Проверка `py` launcher:

```cmd
py -0p
```

Команда показывает установленные интерпретаторы и их пути. Если `py` не найден,
переустановите Python с python.org с включённым launcher.

Проверка Tkinter:

```cmd
py -3 -c "import tkinter; print(tkinter.TkVersion)"
```

Если команда падает, GUI работать не будет. Переустановите Python с python.org,
а не Microsoft Store-сборку.

---

## 1. Запуск из исходников

### 1.1. Подготовка папки

Скопируйте проект, например, в:

```text
C:\Users\<Вас>\sales_planner
```

Не используйте `C:\Program Files` и другие защищённые каталоги: туда может
не хватить прав для записи результатов.

Откройте cmd и перейдите в папку проекта:

```cmd
cd /d C:\Users\<Вас>\sales_planner
```

Проверьте, что рядом лежат:

```text
planner.py
configs\horizons.yaml
tests\fixtures\sales_fact.csv
```

Структура исходников и мест хранения:

```mermaid
flowchart TB
    SRC["C:/Users/user/sales_planner"] --> CODE["planner.py · gui.py · workflow.py"]
    SRC --> CONF["configs/horizons.yaml · configs/model.yaml"]
    SRC --> ML["ml/ и src/"]
    SRC --> TESTS["tests/ и tests/fixtures/"]
    CODE --> DATA["data/ — результаты из исходников"]
    CONF --> BUILD["build_windows.bat"]
    ML --> BUILD
    BUILD --> DIST["dist/ — onedir-пакеты"]
    DIST --> APPDATA["%LOCALAPPDATA%/SalesPlanner/data — результаты сборки"]
```

### 1.2. Установка зависимостей

```cmd
py -3 -m pip install -r requirements.txt
```

`requirements.txt` включает `pandas`, `openpyxl`, `pyarrow`, `PyYAML`,
`holidays`, `lightgbm`, `statsmodels`, `prefect`, `jinja2`, `plotly`,
`streamlit` и `pytest`. Runtime работает без сети; Streamlit слушает только
`127.0.0.1` и не отправляет телеметрию.

Проверка:

```cmd
py -3 -c "import pandas, openpyxl, pyarrow, yaml, lightgbm; print(pandas.__version__, openpyxl.__version__)"
```

Для GUI дополнительно:

```cmd
py -3 -c "import tkinter; print(tkinter.TkVersion)"
```

### 1.3. Запуск графического интерфейса

```cmd
py -3 planner.py gui
```

Откроется окно «Планировщик продаж». Кнопка «Полный цикл» выполняет:

```text
ингест → базовая линия → сезонность → прогноз → дезагрегация → валидация → экспорт
```

Отдельные кнопки запускают каждую команду по отдельности. Блок `ML` содержит
восемь кнопок: `1. Подготовить данные`, `2. Обучить модель`,
`3. Сравнить с ETS`, `4. Проверить качество`, `5. KPI портфель×месяц`,
`6. Сделать прогноз`, `7. Проверить утечки`, `8. Выгрузить в Excel`. Они
выполняются в фоне, показывают процент и этап и пишут результат в общий лог.
Результаты пишутся в `data\` внутри папки проекта.

Окно `Дашборд` открывается в светлой теме: при запуске видны KPI-карточки,
блок «Почему WAPE высокий» с разбором по нулям, смещению, фолдам и сегментам,
а также графики прогноза, недельных итогов с ETS и WAPE по фолдам.

```mermaid
flowchart TB
    G["Главное окно GUI"] --> C["Полный цикл"]
    G --> M["Блок ML"]
    G --> L["Общий лог"]
    M --> D["Дашборд"]
    D --> W["Окно ML-дашборд: светлая тема + KPI + разбор WAPE"]
    W --> S["Список Запуск (run_id)"]
    W --> T0["Обзор с графиками"]
    W --> T1["Реестр"]
    W --> T2["Метрики"]
    W --> T3["Прогноз"]
    W --> T4["Аудит"]
    W --> T5["Данные и качество"]
    W --> T6["Манифест"]
    W --> H["Сгенерировать / Открыть HTML"]
    C --> L
    M --> L
```

### 1.4. Запуск CLI

```cmd
py -3 planner.py --help
py -3 planner.py ingest --input C:\data\sales_fact.csv
py -3 planner.py ingest --input C:\data\sales.xlsx --sheet "Данные"
py -3 planner.py ingest --input C:\data\sales.xlsx --sheet 2
py -3 planner.py baseline --weeks 52 --exclude-promo
py -3 planner.py season --method ratio --period weekly
py -3 planner.py forecast --horizon 6w --level sku,client
py -3 planner.py disaggregate --from 6w --to 3w --method proportional
py -3 planner.py validate --check hierarchy,sums
py -3 planner.py export --format xlsx --version v1
```

Внешний файл факта передаётся абсолютным путём. Относительные пути ищутся
внутри каталога данных приложения. Пути с пробелами заключайте в кавычки:

```cmd
py -3 planner.py ingest --input "C:\Мои данные\sales_fact.csv"
```

### 1.5. Форматы входного файла

Поддерживаются:

```text
.csv, .txt  — CSV с автоопределением кодировки и разделителя
.xlsx, .xlsm — Excel с выбором листа
```

Для CSV:

- кодировки `UTF-8`, `UTF-8 BOM`, `Windows-1251`;
- разделители `,`, `;`, табуляция, `|`;
- кодировка и разделитель определяются по первой строке;
- если файл прочитан как одна колонка, проверьте разделитель и строку заголовков.

Канонический контракт — 25 колонок, из них 24 обязательны. `Доля возврата`
необязательна. Поддерживаются алиасы выгрузок: `Отгружено, шт`,
`Отгружено, кг`, `Сумма без НДС, RUR`, `Сумма с НДС, RUR`,
`Остаточный срок годности, %`, `Недогруз, шт`. Числа могут содержать пробелы
тысяч, запятую и `%`; даты — `ГГГГ-ММ-ДД` или `ДД.ММ.ГГГГ`.

Для XLSX:

- без `--sheet` читается первый лист;
- `--sheet "Данные"` выбирает лист по имени;
- `--sheet 1` — первый лист, `--sheet 2` — второй;
- если лист не найден, сообщение перечисляет доступные листы.

Для CSV параметр `--sheet` недопустим: будет ошибка данных с кодом `1`.
Формат `.xls` не поддерживается — пересохраните книгу как `.xlsx`.

### 1.6. Проверка полного цикла из исходников

```cmd
py -3 planner.py ingest --input tests\fixtures\sales_fact.csv
py -3 planner.py baseline --weeks 52 --exclude-promo
py -3 planner.py season --method ratio --period weekly
py -3 planner.py forecast --horizon 6w --level sku,client
py -3 planner.py disaggregate --from 6w --to 3w --method proportional
py -3 planner.py validate --check hierarchy,sums
py -3 planner.py export --format xlsx --version v1
```

Порядок вызовов внутри «Полного цикла»:

```mermaid
sequenceDiagram
    autonumber
    actor U as Пользователь
    participant G as GUI
    participant W as workflow.py
    participant S as data/
    U->>G: Полный цикл
    G->>W: ingest → baseline → season
    W->>S: sales_fact.json, baseline.json, seasonal_indices.json
    G->>W: forecast → disaggregate
    W->>S: forecast_6w.json, versions/vN.json, plan_3w.json
    G->>W: validate → export
    W->>S: validation_report.json, exports/vN.xlsx
    W-->>G: итоговый Result
    G-->>U: строка в общем логе
```

На демонстрационной фикстуре:

- `ingest`: 10 строк и 25 колонок;
- `forecast`: сумма `138.0`;
- `validate`: статус `fail` из-за намеренного дубля и разрыва;
- `export`: `data\exports\v1.xlsx`.

---

## 2. Сборка `.exe`

Сборка выполняется **только на нативном Windows**. PyInstaller не умеет
кросс-компилировать, поэтому из WSL или Linux `.exe` не получить.

### 2.1. Перейдите в папку проекта

```cmd
cd /d C:\Users\<Вас>\sales_planner
```

Убедитесь, что рядом лежат:

```text
build_windows.bat
build_cli.spec
build_gui.spec
app_cli.py
app_gui.py
configs\horizons.yaml
```

### 2.2. Запустите сборку

Только `.exe`:

```cmd
build_windows.bat
```

`exe` и установщик одной командой:

```cmd
build_all.bat
```

`build_all.bat` сначала вызывает `build_windows.bat`, затем `build_installer.bat`.
Если exe уже собран и менялся только NSIS-скрипт, можно пропустить пересборку:

```cmd
build_installer.bat skip-build
```

Скрипт:

1. выбирает Python 3.10+ с `tkinter` (`py -3`, затем `python`; принудительно —
   `set PYTHON_EXE=C:\Path\to\python.exe`);
2. устанавливает зависимости из `requirements.txt` и `pyinstaller`;
3. собирает CLI-версию `dist\SalesPlanner\SalesPlanner.exe`;
4. собирает GUI-версию `dist\SalesPlannerGUI\SalesPlannerGUI.exe`;
5. собирает NSIS-установщик `dist\installer\SalesPlannerSetup.exe`.

Первая сборка может занять несколько минут. Антивирус может временно
замедлить запись файлов — это нормально. Весь вывод пишется в `build.log` рядом
со скриптами; при ошибке последние строки журнала выводятся в консоль.

```mermaid
flowchart LR
    A["build_all.bat"] --> A1["build_windows.bat"]
    A1 --> B["pip install requirements + pyinstaller"]
    B --> C["PyInstaller: build_cli.spec"]
    B --> D["PyInstaller: build_gui.spec"]
    C --> E["dist/SalesPlanner/SalesPlanner.exe"]
    D --> F["dist/SalesPlannerGUI/SalesPlannerGUI.exe"]
    E --> G["_internal: DLL, Python, шаблоны"]
    F --> G
    A --> I["build_installer.bat + makensis"]
    I --> J["dist/installer/SalesPlannerSetup.exe"]
    G --> H["Запуск только вместе с папкой dist"]
    J --> H
```

### 2.3. Что получилось

```text
dist\SalesPlanner\SalesPlanner.exe          — консольная версия, все подкоманды
dist\SalesPlannerGUI\SalesPlannerGUI.exe    — графическое окно без консоли
dist\installer\SalesPlannerSetup.exe        — графический NSIS-установщик
```

Это `onedir`-сборка: **`exe` работает только вместе со своей папкой `dist`**.
Не копируйте `exe` отдельно на другой компьютер — перенесите всю папку
`dist\SalesPlanner\` или `dist\SalesPlannerGUI\`.

Внутри папок находятся DLL, библиотеки Python и каталог `_internal`. Если
`_internal` отсутствует или повреждён, `.exe` не запустится.

### 2.4. Чистая пересборка

Если сборка ведёт себя странно, удалите артефакты и повторите:

```cmd
rmdir /s /q build
rmdir /s /q dist
build_all.bat
```

Не удаляйте `data\`, если в ней есть нужные результаты. `build\` и `dist\`
содержат только артефакты сборки.

### 2.5. Установщик NSIS

Для `build_all.bat` нужен NSIS 3+ с `makensis.exe`. Скрипт ищет его так:

1. переменную `NSIS_PATH` (путь к папке NSIS или сразу к `makensis.exe`);
2. `makensis` в `PATH`;
3. `C:\Program Files (x86)\NSIS\makensis.exe`;
4. `C:\Program Files\NSIS\makensis.exe`.

Пример явного указания:

```cmd
set NSIS_PATH=C:\Program Files (x86)\NSIS
build_all.bat
```

Источник — `installer\sales_planner.nsi`. Это графический мастер MUI2 на русском
языке с лицензией MIT (`LICENSE`). Установка идёт для текущего пользователя в
`%LOCALAPPDATA%\Programs\SalesPlanner`, без прав администратора. Мастер создаёт
ярлык GUI на рабочем столе и пункт `Sales Planner (CLI)` в меню «Пуск». При
удалении программные файлы удаляются, а `%LOCALAPPDATA%\SalesPlanner\data`
остаётся.

Если NSIS не найден, `build_installer.bat` пишет ошибку в `build.log` и
выводит последние строки журнала. exe-файлы при этом уже будут лежать в `dist`.

---

## 3. Запуск готовой сборки

```mermaid
flowchart TD
    A["Готовая папка dist или установщик"] --> B{"Нужен графический интерфейс?"}
    B -- да --> C["SalesPlannerGUI.exe / ярлык на рабочем столе"]
    B -- нет --> D["SalesPlanner.exe --help / команда"]
    C --> E["data в %LOCALAPPDATA%/SalesPlanner"]
    D --> E
    E --> F["versions / exports / reports / registry.sqlite"]
```

После `build_all.bat` можно запустить установщик
`dist\installer\SalesPlannerSetup.exe`: он создаст ярлык GUI на рабочем столе
и пункт `Sales Planner (CLI)` в меню «Пуск». Программа будет установлена в
`%LOCALAPPDATA%\Programs\SalesPlanner`; права администратора не нужны.

Без установки — двойной клик:

```text
dist\SalesPlannerGUI\SalesPlannerGUI.exe
```

Или из cmd:

```cmd
dist\SalesPlannerGUI\SalesPlannerGUI.exe
```

Кнопка «Обзор» сохраняет абсолютный путь к выбранному CSV/XLSX, поэтому файл
может лежать в любой папке. Для XLSX при необходимости заполните поле
«Лист XLSX»: имя листа или номер, где `1` — первый.

### 3.2. CLI

```cmd
dist\SalesPlanner\SalesPlanner.exe --help
dist\SalesPlanner\SalesPlanner.exe ingest --input C:\data\sales_fact.csv
dist\SalesPlanner\SalesPlanner.exe ingest --input C:\data\sales.xlsx --sheet "Данные"
dist\SalesPlanner\SalesPlanner.exe baseline --weeks 52 --exclude-promo
dist\SalesPlanner\SalesPlanner.exe forecast --horizon 6w --level sku,client
dist\SalesPlanner\SalesPlanner.exe validate --check hierarchy,sums
dist\SalesPlanner\SalesPlanner.exe export --format xlsx --version v1
dist\SalesPlanner\SalesPlanner.exe gui
```

Последняя команда откроет GUI из CLI-сборки; для обычного использования
удобнее `SalesPlannerGUI.exe`.

### 3.3. Коды возврата

| Код | Значение |
|---|---|
| `0` | команда выполнена |
| `1` | ошибка данных, файла, листа, версии, GUI или неподдерживаемое доменное значение |
| `2` | ошибка аргументов `argparse`: неизвестная команда, отсутствует обязательный флаг, недопустимое `choices` |

Проверка в cmd:

```cmd
dist\SalesPlanner\SalesPlanner.exe ingest --input C:\data\net.csv
echo Exit code: %ERRORLEVEL%
```

---

## 4. Где хранятся данные

В собранном приложении изменяемые данные находятся вне папки `dist`:

```text
%LOCALAPPDATA%\SalesPlanner\data\
    sales_fact.json
    baseline.json
    seasonal_indices.json
    forecast_6w.json
    forecast_3w.json
    plan_3w.json
    validation_report.json
    versions\
    exports\
```

Открыть папку из cmd:

```cmd
explorer "%LOCALAPPDATA%\SalesPlanner\data"
```

Если переменная `LOCALAPPDATA` недоступна, приложение использует
`%USERPROFILE%\AppData\Local\SalesPlanner\data`.

```mermaid
flowchart LR
    EXE["SalesPlanner.exe / SalesPlannerGUI.exe"] --> CFG["configs/horizons.yaml внутри пакета"]
    EXE --> DATA["%LOCALAPPDATA%/SalesPlanner/data"]
    DATA --> FACT["sales_fact.json · baseline.json · прогнозы"]
    DATA --> VER["versions/ · exports/"]
    DATA --> MLART["registry.sqlite · manifests/ · reports/ · dashboard.html"]
    SRC["configs/horizons.yaml в исходниках"] --> BUILD["Пересборка build_windows.bat"]
    BUILD --> CFG
```

`configs\horizons.yaml` вшит в `.exe` и не копируется в `%LOCALAPPDATA%`.
Чтобы изменить константы, правьте конфиг в исходниках и пересоберите приложение.

Внешний входной файл читается только по указанному пути. Приложение не
перезаписывает исходный CSV/XLSX; оно пишет только производные файлы в
`%LOCALAPPDATA%\SalesPlanner\data`.

---

## 5. Ярлык на рабочем столе

Если используется установщик NSIS, ярлыки уже созданы мастером: GUI — на
рабочем столе, CLI — в меню «Пуск» как `Sales Planner (CLI)`. Дополнительно создавать
ярлыки вручную не нужно.

Для переносной сборки без установки:

1. Откройте `dist\SalesPlannerGUI\`.
2. Правый клик по `SalesPlannerGUI.exe` → `Отправить` → `Рабочий стол (создать ярлык)`.
3. У ярлыка проверьте «Рабочая папка»:
   `C:\Users\<Вас>\sales_planner\dist\SalesPlannerGUI`.
4. Для CLI-ярлыка используйте `dist\SalesPlanner\SalesPlanner.exe` и такую же
   рабочую папку.

Не меняйте путь к `exe`: в `onedir` рядом должны остаться DLL и каталог
`_internal`. Если ярлык ссылается на перемещённый или удалённый `exe`, Windows
покажет ошибку поиска файла.

---

## 6. Проверка сборки

После сборки проверьте не только тесты исходников, но и оба `.exe`.

### 6.1. CLI

```cmd
dist\SalesPlanner\SalesPlanner.exe --help
dist\SalesPlanner\SalesPlanner.exe ingest --input C:\data\sales_fact.csv
dist\SalesPlanner\SalesPlanner.exe baseline --weeks 52 --exclude-promo
dist\SalesPlanner\SalesPlanner.exe forecast --horizon 6w --level sku,client
dist\SalesPlanner\SalesPlanner.exe disaggregate --from 6w --to 3w
dist\SalesPlanner\SalesPlanner.exe validate --check hierarchy,sums
dist\SalesPlanner\SalesPlanner.exe export --format xlsx --version v1
```

Если нужен тестовый файл, скопируйте фикстуру из исходников:

```cmd
mkdir C:\data
copy tests\fixtures\sales_fact.csv C:\data\sales_fact.csv
```

### 6.2. GUI

1. Запустите `SalesPlannerGUI.exe`.
2. Выберите CSV или XLSX через «Обзор».
3. При необходимости укажите лист XLSX.
4. Нажмите «Полный цикл».
5. Убедитесь, что в логе появились все этапы и нет диалога ошибки.
6. Откройте `%LOCALAPPDATA%\SalesPlanner\data` и проверьте файлы результатов.
7. Откройте `exports\v1.xlsx` в Excel.
8. Нажмите `Дашборд`: окно откроется в светлой теме, первой будет вкладка
   `Обзор` с KPI, блоком «Почему WAPE высокий» и графиками; всего проверьте
   семь вкладок и кнопку
   `Сгенерировать HTML`. Запуск можно переключить списком `Запуск` в панели окна.
9. Убедитесь, что появился `reports\dashboard.html`; кнопка `Открыть HTML`
   должна открыть его в браузере по умолчанию.

### 6.3. Что должно сохраниться

- данные остаются после закрытия и повторного запуска;
- новая версия прогноза получает следующий `vN`;
- экспорт открывается в Excel;
- входной CSV/XLSX не изменяется;
- повторный запуск не требует повторной установки зависимостей.

---

## 7. Обновление, резервные копии и сброс

### 7.1. Обновление приложения

1. Закройте GUI и все CLI-процессы.
2. Соберите новую версию в исходниках:

   ```cmd
   build_all.bat
   ```

   Если менялся только код GUI/CLI и установщик не нужен, достаточно
   `build_windows.bat`. Если exe уже собран — `build_installer.bat skip-build`.

3. Для установленной версии запустите новый `SalesPlannerSetup.exe`: мастер
   заменит программные файлы и сохранит данные. Для переносной версии замените
   папки `dist\SalesPlanner\` и `dist\SalesPlannerGUI\` целиком.
4. Не удаляйте `%LOCALAPPDATA%\SalesPlanner\data`: там лежат ваши результаты.
5. Запустите оба `.exe` и проверьте `--help` и «Полный цикл».

Обновление `exe` не переносит данные автоматически: они уже лежат в
`%LOCALAPPDATA%` и сохраняются между сборками.

### 7.2. Резервная копия результатов

Закройте приложение и скопируйте папку данных:

```cmd
xcopy "%LOCALAPPDATA%\SalesPlanner\data" "D:\backup\SalesPlanner_data" /E /I /Y
```

Для восстановления скопируйте содержимое обратно в
`%LOCALAPPDATA%\SalesPlanner\data`, не меняя структуру подпапок `versions\`
и `exports\`.

Автоматических резервных копий нет. Перед экспериментами с версиями и
экспортами делайте копию вручную.

### 7.3. Полный сброс результатов

```cmd
rmdir /s /q "%LOCALAPPDATA%\SalesPlanner"
```

Делайте это только если результаты больше не нужны. Команда удаляет факт,
базовую линию, версии, отчёты и экспорты. Исходные CSV/XLSX в других папках
не затрагиваются.

Для установленной версии откройте `Параметры → Приложения → Установленные
приложения`, найдите `Sales Planner` и нажмите `Удалить`. Мастер NSIS удалит
`%LOCALAPPDATA%\Programs\SalesPlanner` и ярлыки, но оставит
`%LOCALAPPDATA%\SalesPlanner\data`.

Для переносной версии удалите папки `dist\SalesPlanner\` и
`dist\SalesPlannerGUI\` (или весь `dist\`).

---

## 8. Тесты на Windows

Тесты проверяют исходники, а не собранный `.exe`:

```cmd
cd /d C:\Users\<Вас>\sales_planner
py -3 -m unittest discover -s tests -v
```

Ожидаемо:

```text
Ran 250+ tests ... OK (E2E без ML_E2E=1 пропускается)
```

Тесты покрывают чтение CSV/XLSX, кодировки, разделители, выбор листа,
нормализацию заголовков, полный цикл, GUI, публичный контекст дашборда,
семь вкладок GUI-дашборда с графиками, контракты
`load_dashboard`/`export_dashboard`, ML-признаки,
rolling-origin, аудит утечек, обучение, оценку и прогноз, а также коды ошибок.
Сборку проверяйте отдельно запуском обоих `.exe`, как описано в разделе 6.

---

## 9. Частые проблемы

```mermaid
flowchart TD
    A["Проблема при запуске"] --> B{"Ошибка Python/import?"}
    B -- да --> C["Проверить PATH, pip и tkinter"]
    B -- нет --> D{"Ошибка данных?"}
    D -- да --> E["Путь, лист, кодировка, разделитель, колонки"]
    D -- нет --> F{"Ошибка сборки?"}
    F -- да --> G["cmd в корне проекта, интернет, удалить build/ и dist/"]
    F -- нет --> H{"GUI не открывается?"}
    H -- да --> I["Обычный сеанс Windows, tkinter, не service-сессия"]
    H -- нет --> J["Проверить код возврата и текст в stderr"]
```
| Симптом | Что делать |
|---|---|
| `py is not recognized` | Переустановите Python с python.org с флагом `Add Python to PATH` или вызовите Python полным путём |
| `No module named pandas` | `py -3 -m pip install -r requirements.txt` |
| `No module named openpyxl` | `py -3 -m pip install openpyxl` |
| `No module named jinja2` | `py -3 -m pip install jinja2`; вкладки GUI-дашборда работают и без него, но HTML/Markdown-отчёты требуют пакет |
| `No module named lightgbm` | `py -3 -m pip install lightgbm` |
| `scikit-learn is required` | Используйте обновлённый `ml/`; sklearn не требуется |
| `Дата среза позже последней даты данных` | Укажите `--as-of` не позже максимума в файле |
| `No module named tkinter` | Переустановите Python с python.org, не Microsoft Store-сборку; при сборке задайте `PYTHON_EXE` |
| `Входной файл не найден` | Передайте абсолютный путь: `C:\data\sales_fact.csv`; проверьте регистр и расширение |
| `Входной файл пуст` | Файл имеет размер 0 байт; сохраните данные заново |
| `Отсутствуют обязательные колонки` | Проверьте шапку в первой строке нужного листа; разделитель CSV определяется автоматически, но названия колонок должны совпадать с контрактом или поддерживаемым алиасом. `Доля возврата` необязательна |
| `похоже, файл не разделён` | Проверьте разделитель CSV и строку заголовков; возможно, выбран не тот лист XLSX |
| `Параметр sheet применим только к XLSX` | Уберите `--sheet` для CSV |
| `не удалось определить кодировку CSV` | Пересохраните файл в UTF-8 или Windows-1251 |
| `Лист не найден` | Укажите имя или номер листа из сообщения: `--sheet "Данные"` или `--sheet 1` |
| `.xls` не читается | Пересохраните книгу как `.xlsx` или `.xlsm` |
| `Некорректные числовые значения метрики` | Проверьте `Отгружено шт` или `Сумма без НДС`; пустые значения и `-` допустимы, текст — нет |
| `Некорректные даты во входных данных` | Используйте `ГГГГ-ММ-ДД` или `ДД.ММ.ГГГГ` |
| `Неподдерживаемый горизонт` | Используйте `3w` или `6w` |
| `Неизвестные проверки` | Используйте `hierarchy`, `sums`, `duplicates`, `continuity`, `nonnegative` |
| GUI не открывается | Запустите из обычного пользовательского сеанса Windows, не из service/сессии без рабочего стола; проверьте Tkinter |
| `_internal` не найден | Не копируйте `.exe` отдельно; переносите всю папку `dist\SalesPlannerGUI\` |
| SmartScreen предупреждает о `.exe` | Файл собран локально и не подписан; проверьте путь и запускайте только свою сборку |
| Сборка падает | Убедитесь, что cmd открыт в корне проекта и есть интернет; смотрите `build.log`; при необходимости удалите `build\` и `dist\` |
| `makensis.exe not found` | Установите NSIS 3+, добавьте в PATH или задайте `NSIS_PATH`; exe уже будет в `dist` |
| NSIS-установщик не создаёт ярлык | Перезапустите `dist\installer\SalesPlannerSetup.exe` или проверьте `%LOCALAPPDATA%\Programs\SalesPlanner` |
| Дашборд открылся без графиков | Проверьте наличие прогноза и фолдов; нажмите `Обновить`; для HTML нажмите `Сгенерировать HTML` |
| Изменения конфига не видны в `.exe` | Конфиг вшит в сборку — пересоберите `build_windows.bat` или `build_all.bat` |
| `Access is denied` при записи | Не используйте `C:\Program Files`; запускайте из пользовательской папки и проверьте антивирус |
| Долгий путь не открывается | Сократите путь к CSV/XLSX или перенесите файл в `C:\data` |
| Код `1` вместо `0` | Смотрите текст `Ошибка данных:` в stderr; это ошибка файла/данных/GUI, а не синтаксиса команд |
| Код `2` | Ошибка аргументов: проверьте `--help`, обязательные флаги и допустимые значения |

---

## 10. Ограничения и безопасность

- Сборка `.exe` невозможна из WSL/Linux.
- `onedir`-пакет нельзя урезать до одного `exe`.
- Runtime не использует сеть и платные API.
- Конфиг вшит в пакет; для изменения констант нужна пересборка.
- Приложение не принимает финансовых решений: результат — информационная
  поддержка планирования.
- Данные продаж могут быть коммерчески чувствительными. Не публикуйте
  `%LOCALAPPDATA%\SalesPlanner\data` и папку `dist\` без необходимости.
- Автоматических резервных копий нет; копируйте данные вручную.
- Тесты исходников не заменяют проверку собранных `.exe`.
