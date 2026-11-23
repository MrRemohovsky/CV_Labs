import csv
import math
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
MAX_SEARCH_ANGLE = 25
DEFAULT_THRESHOLD = 2


def read_image(path):
    """Читает цветное изображение через байты файла."""
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    return image


def save_image(path, image):
    """Сохраняет изображение в формате, заданном расширением."""
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"Не удалось сохранить изображение: {path}")
    path.write_bytes(encoded.tobytes())


def find_horizon(image):
    """Ищет горизонт по границам Canny и отрезкам Хафа."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    smoothed = cv2.GaussianBlur(gray, (5, 5), 1.2)
    edges = cv2.Canny(smoothed, 35, 95)
    # Верх и низ кадра исключаем из поиска.
    edges[:round(0.15 * height), :] = 0
    edges[round(0.85 * height):, :] = 0
    # Хаф даёт отрезки, из которых выбираем кандидата на горизонт.
    segments = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=max(18, width // 14),
                               minLineLength=max(20, width // 5), maxLineGap=max(5, width // 30))
    if segments is None:
        return None, edges

    ys, xs = np.nonzero(edges)
    best_support = None
    best_coverage = 0.0
    for x0, y0, x1, y1 in segments.reshape(-1, 4):
        if x0 > x1:
            x0, y0, x1, y1 = x1, y1, x0, y0
        if x1 == x0:
            continue
        slope = (y1 - y0) / (x1 - x0)
        if abs(math.degrees(math.atan(slope))) > MAX_SEARCH_ANGLE:
            continue
        intercept = y0 - slope * x0
        # Берём точки границы не дальше трёх пикселей от линии по вертикали.
        supported = np.abs(ys - (slope * xs + intercept)) <= 3
        # Считаем столбцы с точками границы вдоль отрезка.
        coverage = np.unique(xs[supported]).size / width
        if coverage >= 0.35 and coverage > best_coverage:
            best_support = supported
            best_coverage = coverage

    if best_support is None:
        return None, edges

    # Уточняем угол только у линии с наибольшим покрытием по ширине.
    points = np.column_stack((xs[best_support], ys[best_support])).astype(np.float32)
    line = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01).reshape(-1)
    vx, vy, x, y = (float(value) for value in line)
    slope = vy / vx
    angle = math.degrees(math.atan(slope))
    return (best_coverage, angle, y - slope * x, slope), edges


def annotate(image, horizon, threshold):
    """Рисует найденную линию и подписывает угол наклона."""
    result = image.copy()
    if horizon is None:
        message = "Horizon not found"
    else:
        _, angle, intercept, slope = horizon
        end = image.shape[1] - 1
        cv2.line(result, (0, round(intercept)), (end, round(intercept + slope * end)),
                 (0, 210, 255), 2, cv2.LINE_AA)
        # Завал может быть в обе стороны, поэтому сравниваем модуль угла.
        state = "tilted" if abs(angle) > threshold else "level"
        message = f"{angle:+.2f} deg  |  {state}"
    cv2.rectangle(result, (6, 6), (min(result.shape[1] - 1, 310), 39), (0, 0, 0), -1)
    cv2.putText(result, message, (13, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 255, 255), 1, cv2.LINE_AA)
    return result, message


def run(threshold):
    """Обрабатывает снимки из data и сохраняет результаты."""
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    with (output / "angles.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("image", "angle_deg", "edge_coverage", "result"))
        for path in (ROOT / "data").glob("*.png"):
            image = read_image(path)
            height, width = image.shape[:2]
            scale = min(1, 960 / width, 720 / height)
            if scale < 1:
                image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                                   interpolation=cv2.INTER_AREA)
            horizon, edges = find_horizon(image)
            result, message = annotate(image, horizon, threshold)
            name = path.stem
            save_image(output / f"{name}_result.png", result)
            save_image(output / f"{name}_edges.png", edges)
            if horizon is None:
                writer.writerow((path.name, "", "", "not found"))
            else:
                coverage, angle, _, _ = horizon
                writer.writerow((path.name, f"{angle:.3f}", f"{coverage:.3f}",
                                 "tilted" if abs(angle) > threshold else "level"))
            print(f"{path.name}: {message}")


if __name__ == "__main__":
    run(DEFAULT_THRESHOLD)

