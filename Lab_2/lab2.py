from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent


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


def add_stroke(mask, start, end, radius):
    """Добавляет штрих к маске и возвращает область штриха."""
    x0, y0 = start
    x1, y1 = end
    height, width = mask.shape
    left, right = max(0, min(x0, x1) - radius), min(width, max(x0, x1) + radius + 1)
    top, bottom = max(0, min(y0, y1) - radius), min(height, max(y0, y1) + radius + 1)
    y, x = np.ogrid[top:bottom, left:right]

    # Расстояние до отрезка даёт непрерывный след между событиями мыши.
    dx, dy = x1 - x0, y1 - y0
    position = ((x - x0) * dx + (y - y0) * dy) / max(1, dx * dx + dy * dy)
    position = np.clip(position, 0, 1)
    distance = np.hypot(x - (x0 + position * dx), y - (y0 + position * dy))
    weight = np.clip((radius - distance) / (radius / 3), 0, 1)

    # Старый след не стирается, даже если пройти по нему меньшим кругом.
    area = (slice(top, bottom), slice(left, right))
    region = mask[area]
    np.maximum(region, weight, out=region)
    return area


def blend(background, gray, mask):
    """Смешивает цветной фон и серую копию по накопленной маске."""
    weight = mask[:, :, None]
    return np.rint(background * (1 - weight) + gray * weight).astype(np.uint8)


def interactive(image):
    """Обесцвечивает пройденные мышью участки и возвращает итоговый кадр."""
    window = "Lab 2"
    background = cv2.GaussianBlur(image, (31, 31), sigmaX=15, sigmaY=15)
    gray = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    result = background.copy()
    mask = np.zeros(image.shape[:2], dtype=np.float32)
    height, width = mask.shape
    radius = 50
    previous = None

    def change_radius(value):
        """Меняет радиус для следующего прохода мыши."""
        nonlocal radius, previous
        radius = max(5, value)
        previous = None

    def move_mouse(event, x, y, flags, param):
        """Продолжает след и обновляет изображение при движении мыши."""
        nonlocal previous
        if event != cv2.EVENT_MOUSEMOVE:
            return
        if not (0 <= x < width and 0 <= y < height):
            previous = None
            return
        point = (x, y)
        area = add_stroke(mask, previous or point, point, radius)
        previous = point
        # Пересчитываем только участок вокруг нового мазка.
        result[area] = blend(background[area], gray[area], mask[area])
        cv2.imshow(window, result)

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.imshow(window, result)
    cv2.createTrackbar("Radius", window, radius, 200, change_radius)
    cv2.setTrackbarMin("Radius", window, 5)
    cv2.setMouseCallback(window, move_mouse)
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
    return result


if __name__ == "__main__":
    image = read_image(ROOT / "data" / "input.png")
    result = interactive(image)
    save_image(ROOT / "results" / "result.png", result)

