import csv
import math
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
QUALITIES = range(0, 101, 5)


def read_image(path):
    """Читает цветное изображение через байты файла."""
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    return image


def similarity(original, changed):
    """Вычисляет MSE, PSNR и SSIM для двух изображений."""
    original = original.astype(np.float64)
    changed = changed.astype(np.float64)
    # MSE — среднее квадратов разностей значений пикселей.
    mse = float(np.mean((original - changed) ** 2))
    # У одинаковых изображений MSE равна нулю, PSNR — бесконечности.
    # 255 — максимум 8-битного канала, 10 * log10 переводит отношение в дБ.
    psnr = math.inf if mse == 0 else 10 * math.log10(255 ** 2 / mse)

    def local_mean(image):
        """Усредняет пиксели в гауссовом окне для расчёта SSIM."""
        # Окно SSIM — 11×11. Сигма 1.5 пикселя задаёт спад веса от центра.
        return cv2.GaussianBlur(image, (11, 11), 1.5)

    # SSIM сравнивает яркость, контраст и структуру в окне.
    mean_original, mean_changed = local_mean(original), local_mean(changed)
    var_original = local_mean(original ** 2) - mean_original ** 2
    var_changed = local_mean(changed ** 2) - mean_changed ** 2
    covariance = local_mean(original * changed) - mean_original * mean_changed
    # Коэффициенты 0.01 и 0.03 задают поправки SSIM для защиты от деления на ноль.
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    numerator = (2 * mean_original * mean_changed + c1) * (2 * covariance + c2)
    denominator = (mean_original ** 2 + mean_changed ** 2 + c1) * (var_original + var_changed + c2)
    ssim_map = numerator / denominator
    # У окна 11×11 по 5 пикселей с каждой стороны от центра.
    if min(original.shape[:2]) > 10:
        ssim_map = ssim_map[5:-5, 5:-5]
    return mse, psnr, float(ssim_map.mean())


def compare():
    """Сжимает исходные PNG и записывает метрики в CSV."""
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    with (output / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(("image", "quality", "mse", "psnr_db", "ssim", "size_bytes"))
        for path in (ROOT / "data").glob("*.png"):
            original = read_image(path)
            name = path.stem
            folder = output / name
            folder.mkdir(exist_ok=True)
            for quality in QUALITIES:
                # Каждый JPEG заново сжимаем из оригинала.
                ok, data = cv2.imencode(".jpg", original, [cv2.IMWRITE_JPEG_QUALITY, quality])
                if not ok:
                    raise ValueError(f"Ошибка JPEG-кодирования: {path}, качество {quality}")
                (folder / f"q{quality:03}.jpg").write_bytes(data.tobytes())
                # Метрики считаем по пикселям декодированной JPEG-копии.
                compressed = cv2.imdecode(data, cv2.IMREAD_COLOR)
                mse, psnr, ssim = similarity(original, compressed)
                writer.writerow((name, quality, f"{mse:.6f}", f"{psnr:.4f}",
                                 f"{ssim:.6f}", data.nbytes))
    print(f"Таблица и JPEG-файлы: {output}")


if __name__ == "__main__":
    compare()

