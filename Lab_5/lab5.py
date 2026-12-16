import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
# Радиус самой маленькой монеты после масштабирования около 30 пикселей.
MIN_RADIUS = 20


def make_mask(image):
    """Отделяет монеты от фона и заполняет просветы от бликов."""
    # Минимум каналов усиливает контраст золотистых монет на белом фоне.
    gray = image.min(axis=2)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    if np.median(border) < 128:
        gray = cv2.bitwise_not(gray)
    # Усредняем по нескольким диаметрам. Ровный фон после деления близок к 180.
    light = cv2.blur(gray, (301, 301))
    gray = cv2.divide(gray, light, scale=180)
    # Смещаем порог Оцу к фону, чтобы сохранить светлые монеты.
    threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
    _, mask = cv2.threshold(gray, (threshold + 180) / 2, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, disk)
    # Заполняем крупные округлые просветы, кроме яркого фона между монетами.
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        x, y, w, h = cv2.boundingRect(contour)
        rounded = 4 * np.pi * area > 0.45 * perimeter ** 2
        if area > 1000 and rounded and gray[y + h // 2, x + w // 2] < 190:
            cv2.drawContours(mask, [contour], 0, 255, -1)
    return mask


def count_coins(image, mask):
    """Считает пятна и разделяет их по центрам монет."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    large = stats[:, cv2.CC_STAT_AREA] >= np.pi * MIN_RADIUS ** 2
    large[0] = False  # Нулевая метка принадлежит фону.
    mask[~large[labels]] = 0
    if not mask.any() or mask.all():
        mask.fill(0)
        return 0, 0

    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    distance = cv2.GaussianBlur(distance, (0, 0), 4)
    # В пределах одного минимального диаметра оставляем самый высокий пик.
    size = 4 * MIN_RADIUS + 1
    maximum = cv2.dilate(distance, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    peaks = (distance == maximum) & (distance >= MIN_RADIUS)
    peaks[[0, -1], :] = False
    peaks[:, [0, -1]] = False
    # Убираем слабые пики в узких перемычках между монетами.
    if peaks.any():
        peaks &= distance > 0.6 * np.median(distance[peaks])
    count, markers, _, centers = cv2.connectedComponentsWithStats(peaks.astype(np.uint8))

    # 1 обозначает фон, 0 — спорные пиксели, от 2 начинаются монеты.
    markers += 1
    markers[(mask > 0) & (markers == 1)] = 0
    cv2.watershed(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), markers)
    coins = 0
    for number in range(1, count):
        region = (markers == number + 1).astype(np.uint8)
        if not region.any():
            continue
        coins += 1
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, (0, 255, 0), 2)
        x, y = centers[number].astype(int)
        for color, width in [((0, 0, 0), 5), ((255, 255, 255), 2)]:
            cv2.putText(image, str(coins), (x - 12, y + 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, color, width, cv2.LINE_AA)
    return int(large.sum()), coins


def main():
    """Обрабатывает фотографии из data и сохраняет результаты."""
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    with (ROOT / "reference.csv").open(encoding="utf-8-sig") as source:
        expected = dict(csv.reader(source))
    with (output / "counts.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "expected", "components", "coins"])
        for path in sorted((ROOT / "data").iterdir()):
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                print("Ошибка чтения", path.name)
                continue
            scale = 1000 / max(image.shape[:2])
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            mask = make_mask(image)
            spots, coins = count_coins(image, mask)
            image = cv2.copyMakeBorder(image, 42, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(image, f"Coins: {coins}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (255, 255, 255), 2)
            for suffix, frame in [("mask", mask), ("result", image)]:
                cv2.imencode(".png", frame)[1].tofile(output / f"{path.stem}_{suffix}.png")
            writer.writerow([path.name, expected.get(path.name, ""), spots, coins])
            print(path.name, spots, coins)


if __name__ == "__main__":
    main()
