import csv
from math import hypot
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
VIDEO = ROOT / "data/Toros.mp4"
ANNOTATIONS = ROOT / "data/gt.txt"
LINE = ((960, 240), (960, 830))  # Линия поперёк прохода, в середине кадра.
WEIGHTS = (ROOT / "weights/yolov8n.pt", ROOT / "weights/yolov8s.pt")
SCALES = (100, 75, 50, 25, 10)  # Проценты от ширины и высоты кадра.
OUTPUT = ROOT / "results"
DEMO_SCALES = (100, 25, 10)  # Прогоны, для которых сохраняем видео.
BAND_PX = 8  # Допуск около линии, чтобы не считать дрожание рамки.
EVENT_COLUMNS = ("frame", "id", "direction")


class Counter:
    """Считает проходы по центрам рамок с одинаковым ID."""

    def __init__(self, line):
        """Запоминает концы контрольного отрезка."""
        (self.x, self.y), (x2, y2) = line
        self.dx, self.dy = x2 - self.x, y2 - self.y
        self.length = hypot(self.dx, self.dy)
        if self.length == 0:
            raise ValueError("Концы линии должны различаться.")
        self.previous = {}
        self.events = []

    def update(self, frame, track_id, x, y):
        """Записывает проход, когда центр оказывается по другую сторону отрезка."""
        # По знаку расстояния видно, с какой стороны центр.
        distance = (self.dx * (y - self.y) - self.dy * (x - self.x)) / self.length
        if abs(distance) <= BAND_PX:
            return
        previous = self.previous.get(track_id)
        self.previous[track_id] = (frame, x, y, distance)
        if previous is None:
            return
        old_frame, old_x, old_y, old_distance = previous
        if old_distance * distance > 0:
            return

        # Ищем пересечение между двумя положениями центра.
        fraction = old_distance / (old_distance - distance)
        cross_x = old_x + fraction * (x - old_x)
        cross_y = old_y + fraction * (y - old_y)
        projection = (cross_x - self.x) * self.dx + (cross_y - self.y) * self.dy
        # Берём пересечения в пределах отрезка.
        if 0 <= projection <= self.length ** 2:
            crossing_frame = round(old_frame + fraction * (frame - old_frame))
            direction = "A_to_B" if distance > 0 else "B_to_A"
            self.events.append((crossing_frame, track_id, direction))


def reference_events(path, line):
    """Вычисляет эталонные проходы из рамок и ID в файле разметки."""
    counter = Counter(line)
    with path.open(encoding="utf-8-sig", newline="") as file:
        # В gt.txt рамки заданы от левого верхнего угла.
        rows = sorted((row for row in csv.reader(file) if row), key=lambda row: int(row[0]))
    for frame, track_id, x, y, w, h, *_ in rows:
        counter.update(int(frame), int(track_id), float(x) + float(w) / 2, float(y) + float(h) / 2)
    return counter.events


def compare_events(predicted, reference, tolerance):
    """Сопоставляет проходы по направлению и кадру, каждое событие один раз."""
    matched = 0
    for direction in ("A_to_B", "B_to_A"):
        found = sorted(frame for frame, _, side in predicted if side == direction)
        expected = sorted(frame for frame, _, side in reference if side == direction)
        i = j = 0
        while i < len(found) and j < len(expected):
            offset = found[i] - expected[j]
            if abs(offset) <= tolerance:
                matched += 1
                i += 1
                j += 1
            elif offset < 0:
                i += 1
            else:
                j += 1
    return len(reference) - matched, len(predicted) - matched


def run(video, weights, line, scale, output):
    """Обрабатывает ролик одной моделью при выбранном масштабе."""
    model = YOLO(weights)
    cow = next(key for key, name in model.names.items() if name == "cow")
    counter = Counter(line)
    capture = cv2.VideoCapture(str(video))
    writer = None
    timings = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        ok, frame = capture.read()
        if not ok or fps <= 0:
            raise ValueError(f"Не удалось открыть видео: {video}")
        height, width = frame.shape[:2]
        if not all(0 <= x < width and 0 <= y < height for x, y in line):
            raise ValueError(f"Линия должна лежать внутри кадра {width}×{height}.")
        if output:
            writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (width, height))
            if not writer.isOpened():
                raise ValueError(f"Не удалось создать видео: {output}")

        frame_number = 0  # Как в разметке.
        # Не даём размеру округлиться до нуля.
        smaller_size = (max(1, width * scale // 100), max(1, height * scale // 100))
        while ok:
            if scale != 100:
                smaller = cv2.resize(frame, smaller_size, interpolation=cv2.INTER_AREA)
                frame = cv2.resize(smaller, (width, height), interpolation=cv2.INTER_LINEAR)

            start = perf_counter()
            # Размер входа YOLO одинаковый во всех прогонах.
            result = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[cow],
                                 imgsz=640, device="cpu", verbose=False)[0]
            timings.append((perf_counter() - start) * 1000)  # Время в мс.
            if result.boxes.id is not None:
                # В xywh сначала идёт центр рамки.
                for track_id, box in zip(result.boxes.id.int().tolist(), result.boxes.xywh.tolist()):
                    counter.update(frame_number, track_id, *box[:2])
            if writer:
                image = result.plot()
                # Жёлтая линия толщиной 3 пикселя.
                cv2.line(image, line[0], line[1], (0, 210, 255), 3)
                cv2.putText(image, f"Crossings: {len(counter.events)}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 210, 255), 2, cv2.LINE_AA)
                writer.write(image)
            frame_number += 1
            ok, frame = capture.read()
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    # Первый кадр в замер не входит, там ещё запускается трекер.
    return counter.events, round(median(timings[1:] or timings), 2), fps


def save_csv(path, header, rows):
    """Сохраняет таблицу с заголовком."""
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    """Запускает все настроенные прогоны и сохраняет сводку."""
    for path in (VIDEO, *WEIGHTS):
        if not path.is_file():
            raise FileNotFoundError(path)
    torch.set_num_threads(4)  # Одинаковое число потоков для обеих моделей.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    reference = reference_events(ANNOTATIONS, LINE) if ANNOTATIONS is not None else None
    expected = len(reference) if reference is not None else ""
    if reference is not None:
        save_csv(OUTPUT / "reference.csv", EVENT_COLUMNS, sorted(reference))

    summary = []
    for weights in WEIGHTS:
        for scale in SCALES:
            name = f"{weights.stem}-{scale}"
            demo = OUTPUT / f"{name}.mp4" if scale in DEMO_SCALES else None
            events, milliseconds, fps = run(VIDEO, weights, LINE, scale, demo)
            save_csv(OUTPUT / f"{name}.csv", EVENT_COLUMNS, sorted(events))
            missed = extra = error = ""
            if reference is not None:
                # Допуск по времени — полсекунды.
                missed, extra = compare_events(events, reference, round(fps / 2))
                error = abs(len(events) - expected)
            summary.append((weights.stem, scale, expected, len(events), error, missed, extra,
                            milliseconds))
            print(f"{name}: {len(events)} проходов, {milliseconds} мс/кадр")
    save_csv(OUTPUT / "summary.csv",
             ("model", "scale", "expected", "counted", "abs_error", "missed", "extra", "median_ms"),
             summary)


if __name__ == "__main__":
    main()
