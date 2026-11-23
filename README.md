# Лабораторные работы по компьютерному зрению

В `main` доступны все четыре работы. В каждой ветке `lab-1`–`lab-4` есть одна работа с кодом, исходными изображениями, протоколом и результатами.

## Запуск на Linux

Из корня репозитория один раз настройте окружение. Используйте Python 3.11 или новее. На Debian и Ubuntu для `venv` при необходимости установите пакет `python3-venv`.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r Lab_1/requirements.txt
```

Затем запускайте нужную работу из корня репозитория.

| Ветка | Работа | Команда |
| --- | --- | --- |
| [lab-1](../../tree/lab-1) | Обесцвечивание выделенной области | `.venv/bin/python Lab_1/lab1.py` |
| [lab-2](../../tree/lab-2) | Обесцвечивание с плавным краем | `.venv/bin/python Lab_2/lab2.py` |
| [lab-3](../../tree/lab-3) | Сравнение JPEG-копий | `.venv/bin/python Lab_3/lab3.py` |
| [lab-4](../../tree/lab-4) | Определение заваленного горизонта | `.venv/bin/python Lab_4/lab4.py` |

Первые две работы открывают окно и требуют графического сеанса. На Debian и Ubuntu при отсутствии системных библиотек для OpenCV можно установить `libgl1`, `libglib2.0-0`, `libxcb-cursor0` и `libxkbcommon-x11-0`.

При запуске программы записывают файлы в `results`. Для показа всех работ из одного клона удобно оставить `main`. Если нужно переключаться между ветками и сохранить заново полученные результаты, используйте отдельные рабочие деревья Git.

## Источники изображений

- Работы № 1 и № 3. Снимок Эйлин Коллинз — NASA, общественное достояние. [Документация набора scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut).
- Работы № 2 и № 3. Чашка кофе — Рэйчел Микетти, CC0. [Источник фотографии](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee).
- Работа № 3. Кошка Челси — Стефан ван дер Валт, CC0. [Источник фотографии](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea).
- Работа № 4. Морской пейзаж — İrem Yılmaztürk, лицензия Pexels. Контрольные кадры получены масштабированием, поворотом, обрезкой и добавлением искусственных границ. [Исходный снимок](https://www.pexels.com/photo/serene-seascape-with-clear-blue-ocean-horizon-33507892/).
