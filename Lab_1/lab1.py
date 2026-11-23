from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def read_image(path):
    """Читает цветное изображение через байты файла."""
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    return image


def save_image(path, image):
    """Сохраняет изображение в формате, заданном расширением."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"Не удалось сохранить изображение: {path}")
    path.write_bytes(encoded.tobytes())


def rectangle_from_points(start, end, shape):
    """Возвращает границы выделения в пределах кадра."""
    height, width = shape[:2]
    x0, x1 = sorted(np.clip((start[0], end[0]), 0, width - 1))
    y0, y1 = sorted(np.clip((start[1], end[1]), 0, height - 1))

    # Прибавляем 1, чтобы срез включал правый и нижний края.
    return x0, y0, x1 + 1, y1 + 1


def desaturate(image, gray_bgr, rectangle, percent):
    """Обесцвечивает выделение на копии кадра."""
    result = image.copy()
    if rectangle is None:
        return result

    # Смешиваем цвет и серый только внутри выделенной области.
    x0, y0, x1, y1 = rectangle
    area = (slice(y0, y1), slice(x0, x1))
    weight = percent / 100
    result[area] = cv2.addWeighted(image[area], 1 - weight, gray_bgr[area], weight, 0)
    return result


def interactive(image, gray_bgr):
    """Показывает обесцвечивание и сохраняет кадр при закрытии окна."""
    window = "Lab 1"
    rectangle = None
    start = None
    percent = 100

    def redraw(value=None):
        """Показывает текущий результат с рамкой выделения."""
        nonlocal percent
        if value is not None:
            percent = value
        preview = desaturate(image, gray_bgr, rectangle, percent)
        if rectangle is not None:
            x0, y0, x1, y1 = rectangle
            # Рамка видна только в окне.
            cv2.rectangle(preview, (x0, y0), (x1 - 1, y1 - 1), (30, 245, 255), 2)
        cv2.imshow(window, preview)

    def select(event, x, y, flags, param):
        """Запоминает начало выделения и меняет рамку при перетаскивании."""
        nonlocal start, rectangle
        if event == cv2.EVENT_LBUTTONDOWN:
            start = (x, y)
        elif start is not None and event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            # Обновляем картинку прямо во время протягивания рамки.
            rectangle = rectangle_from_points(start, (x, y), image.shape)
            if event == cv2.EVENT_LBUTTONUP:
                start = None
            redraw()

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.imshow(window, image)
    cv2.createTrackbar("Desaturation %", window, percent, 100, redraw)
    cv2.setMouseCallback(window, select)
    redraw()
    try:
        while True:
            try:
                visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                # Qt может удалить окно до проверки видимости.
                break
            if visible < 1:
                break
            cv2.waitKey(20)
    finally:
        cv2.destroyAllWindows()

    output = RESULTS / "selection.png"
    save_image(output, desaturate(image, gray_bgr, rectangle, percent))
    print(f"Сохранено: {output}")


def main():
    """Готовит серую копию фотографии и открывает окно."""
    image = read_image(ROOT / "data" / "input.png")
    height, width = image.shape[:2]
    scale = min(1, 1000 / width, 650 / height)
    if scale < 1:
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Серой копии нужны три канала для смешивания с цветной.
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    interactive(image, gray_bgr)


if __name__ == "__main__":
    main()

