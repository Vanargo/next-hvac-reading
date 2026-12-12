# Запуск Next HVAC Reading

Версия программы 0.1.0. Команды ниже выполняются в PowerShell из папки проекта. Нужен 64-разрядный Python 3.12. Выпуск проверен на Windows Server 2019. [Задание на разработку](development-handoff.md#устройство-первого-выпуска)

## Подготовить окружение и архив

Поместите ZIP из [паспорта данных](data.md#источник-и-идентичность) в `.work/data/`. Программа проверяет контрольную сумму перед обработкой. Установите зависимости. Для копии с шестью файлами установки в `.work/wheels/` используйте первую команду установки. Для копии, полученной из репозитория без этих файлов, используйте вторую. [Список зависимостей](../requirements-win-x64-py312.txt) · [Режим проверки контрольных сумм pip](https://pip.pypa.io/en/stable/topics/secure-installs/)

```powershell
python -m venv .venv
$hvacPython = '.\.venv\Scripts\python.exe'
& $hvacPython -m pip --isolated install --no-index --find-links .work/wheels --only-binary=:all: --require-hashes -r requirements-win-x64-py312.txt
```

Если установочных файлов нет, тогда после создания окружения выполните:

```powershell
& $hvacPython -m pip --isolated install --only-binary=:all: --require-hashes -r requirements-win-x64-py312.txt
```

Проверка установки и исходных записей:

```powershell
& $hvacPython -m pip check
$hvacArchive = '.work/data/LBNL_FDD_Data_Sets_RTU_all_3.zip'
& $hvacPython -m next_hvac_reading audit --archive $hvacArchive --output .work/first/audit.json
```

В отчёте проверки должно быть 1 843 пригодных интервала. Если команда сообщает об ошибке, проверьте путь к архиву и его контрольную сумму. Для повторного запуска выберите новый путь результата.

## Получить рекомендацию и диагноз

```powershell
& $hvacPython -m next_hvac_reading fit --archive $hvacArchive --output .work/first/model.json
& $hvacPython -m next_hvac_reading recommend --model .work/first/model.json --base examples/base.csv --output .work/first/request.json
Get-Content .work/first/request.json
& $hvacPython -m next_hvac_reading diagnose --model .work/first/model.json --base examples/base.csv --request .work/first/request.json --extra examples/extra.csv --output .work/first/diagnosis.json
Get-Content .work/first/diagnosis.json
```

В примере программа запрашивает `RTU_SA_FLOW`, объёмный расход приточного воздуха. Входные файлы содержат 30 записей с 07:00 до 07:29 местного времени 12 сентября 2020 года. Модель примера обучена на всех четырёх сезонах, включая этот интервал. Для оценки качества используйте результаты проверки по сезонам. [Контракт входов и единицы](development-handoff.md#контракт-команд) · [Результаты сравнения](results.md)

**Источник примера.** Из файла `ORNL_RTU/ERTU_Fall_2020.csv` выбраны один интервал и нужные столбцы. Значения сохранены в исходных единицах. Авторы набора — Jessica Granderson и соавторы, Lawrence Berkeley National Laboratory. [Набор данных, DOI 10.25984/1881324](https://data.openei.org/submissions/5763) · [Описание авторов и данных](https://pmc.ncbi.nlm.nih.gov/articles/PMC10235024/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Повторить сравнение

```powershell
& $hvacPython -m next_hvac_reading evaluate --archive $hvacArchive --output-dir .work/first/evaluation
& $hvacPython -m next_hvac_reading verify --run-dir .work/first/evaluation
& $hvacPython -m unittest discover -s tests -v
```

Папка запуска содержит проверку архива, версии библиотек и программы, прогнозы по интервалам, свод, отметку независимого пересчёта и отчёт `report.md`. Ключ `verified` со значением `true` подтверждает сверку показателей с сохранёнными прогнозами. Команды сохраняют существующие результаты при повторном или неудачном запуске. [Протокол сравнения](experiment-protocol.md)

## Принятые уточнения реализации

- Закреплённая библиотека scikit-learn 1.10.0 позволяет выразить заданное в протоколе ограничение сложности моделей через `alpha=1.0` и `l1_ratio=0.0`. Вклад каждого наблюдения при обучении приведён к среднему весу 1, в том числе для моделей выбора канала. [Протокол, подготовка моделей](experiment-protocol.md#предварительная-обработка-и-модели-диагноза) · [Документация scikit-learn 1.10](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- Для справочного среза по перепаду температур используется обычная медиана по обучающим интервалам. Значения на границе входят в группу «перепад не выше медианы». Итоговый расчёт по основному показателю от этой границы не зависит. [Протокол, правила расчёта](experiment-protocol.md#правило-принятия-решения)
- Программа проверяет соответствие выгруженных параметров расчёту scikit-learn. При отдельной проверке итогов доли правильных ответов сначала пересчитываются внутри каждого дня, затем усредняются по классам и сезонам. Это даёт независимую проверку расчёта через веса отдельных интервалов. [Порядок расчёта](experiment-protocol.md#предварительная-обработка-и-модели-диагноза) · [Критерии приёмки](development-handoff.md#очерёдность-и-приёмка)
