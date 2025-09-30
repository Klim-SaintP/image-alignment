import numpy as np
from skimage.transform import rescale


def find_relative_shift_pyramid(img_a, img_b):
    # Инициализация
    best_shift = np.array([0, 0])
    current_a = img_a.copy()
    current_b = img_b.copy()

    print(f"Исходные размеры: {current_a.shape}")

    # Пирамида: уменьшаем, пока хотя бы одна сторона не станет < 500
    levels = []
    while min(current_a.shape) > 500:
        levels.append((current_a, current_b))
        current_a = rescale(current_a, 0.5, mode='constant', anti_aliasing=True)
        current_b = rescale(current_b, 0.5, mode='constant', anti_aliasing=True)
    levels.append((current_a, current_b))  # Самый маленький уровень
    print(f"Уровни пирамиды: {[img[0].shape for img in levels]}")

    # Поиск сдвига по уровням
    coarse_shift = np.array([0, 0])
    for i, (level_a, level_b) in enumerate(reversed(levels)):
        h, w = level_a.shape
        best_mse = float('inf')
        best_dx, best_dy = coarse_shift[0], coarse_shift[1]
        print(f"Уровень {i}, размер: {h}x{w}, начальный сдвиг: {coarse_shift}")

        # Уточненный диапазон вокруг грубого сдвига (±15)
        for dx in range(max(-15, -15 + coarse_shift[0]), min(16, 16 + coarse_shift[0])):
            for dy in range(max(-15, -15 + coarse_shift[1]), min(16, 16 + coarse_shift[1])):
                shift_h = max(0, -dy)
                shift_w = max(0, -dx)
                overlap_h = min(h, h + dy)
                overlap_w = min(w, w + dx)

                if overlap_h <= shift_h or overlap_w <= shift_w:
                    continue

                roi1 = level_a[shift_h:overlap_h, shift_w:overlap_w]
                roi2 = level_b[shift_h + dy:overlap_h + dy, shift_w + dx:overlap_w + dx]

                if roi1.shape != roi2.shape:
                    continue

                mse = np.mean((roi1 - roi2) ** 2)
                if mse < best_mse:
                    best_mse = mse
                    best_dx, best_dy = dx, dy
                    print(f"Новый лучший сдвиг: [{dx}, {dy}], MSE: {mse}")

        coarse_shift = np.array([best_dx, best_dy])
        print(f"Сдвиг после уровня {i}: {coarse_shift}")

    # Уточняем на исходном изображении
    h, w = img_a.shape
    best_mse = float('inf')
    best_shift = coarse_shift
    print(f"Уточнение на исходном: {h}x{w}, начальный сдвиг: {coarse_shift}")
    for dx in range(max(-15, -15 + coarse_shift[0]), min(16, 16 + coarse_shift[0])):
        for dy in range(max(-15, -15 + coarse_shift[1]), min(16, 16 + coarse_shift[1])):
            shift_h = max(0, -dy)
            shift_w = max(0, -dx)
            overlap_h = min(h, h + dy)
            overlap_w = min(w, w + dx)

            if overlap_h <= shift_h or overlap_w <= shift_w:
                continue

            roi1 = img_a[shift_h:overlap_h, shift_w:overlap_w]
            roi2 = img_b[shift_h + dy:overlap_h + dy, shift_w + dx:overlap_w + dx]

            if roi1.shape != roi2.shape:
                continue

            mse = np.mean((roi1 - roi2) ** 2)
            if mse < best_mse:
                best_mse = mse
                best_shift = np.array([dx, dy])
                print(f"Уточненный сдвиг: [{dx}, {dy}], MSE: {mse}")

    print("Лучший сдвиг:", best_shift)
    return best_shift

# Сохрани в align.py и запусти тесты