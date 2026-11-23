# Лабораторная работа №3. Сравнение JPEG-копий

В каталоге `Lab_3` находятся программа, исходные изображения, протокол и результаты.

## Запуск на Linux

В корне репозитория выполните команды. Для создания окружения используйте Python 3.11 или новее. В Debian и Ubuntu может понадобиться пакет `python3-venv`.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r Lab_3/requirements.txt
.venv/bin/python Lab_3/lab3.py
```

Окружение и зависимости достаточно настроить один раз для каждого клона.

JPEG-копии и таблица метрик сохраняются в `Lab_3/results`.

## Источники изображений

- Работы № 1 и № 3. Снимок Эйлин Коллинз — NASA, общественное достояние. [Документация набора scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut).
- Работы № 2 и № 3. Чашка кофе — Рэйчел Микетти, CC0. [Источник фотографии](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee).
- Работа № 3. Кошка Челси — Стефан ван дер Валт, CC0. [Источник фотографии](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea).
