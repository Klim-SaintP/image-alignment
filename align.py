import numpy as np
import math
from skimage.color import rgb2gray
from skimage.transform import resize


# Read the implementation of the align_image function in pipeline.py
# to see, how these functions will be used for image alignment.


def extract_channel_plates(raw_img, crop):
    h, w = raw_img.shape
    channel_height = h // 3
    r_channel = raw_img[0:channel_height, :]
    g_channel = raw_img[channel_height:2 * channel_height, :]
    b_channel = raw_img[2 * channel_height:3 * channel_height, :]

    r_coords = np.array([0, 0])
    g_coords = np.array([channel_height, 0])
    b_coords = np.array([2 * channel_height, 0])

    if crop:
        crop_height = int(channel_height * 0.8)
        crop_width = int(w * 0.8)
        start_height = int(channel_height * 0.1)
        start_width = int(w * 0.1)

        r_channel = r_channel[start_height:start_height + crop_height, start_width:start_width + crop_width]
        g_channel = g_channel[start_height:start_height + crop_height, start_width:start_width + crop_width]
        b_channel = b_channel[start_height:start_height + crop_height, start_width:start_width + crop_width]

        r_coords = np.array([start_height, start_width])
        g_coords = np.array([channel_height + start_height, start_width])
        b_coords = np.array([2 * channel_height + start_height, start_width])

    unaligned_rgb = (b_channel, g_channel, r_channel)
    coords = (b_coords, g_coords, r_coords)

    return unaligned_rgb, coords




def _to_gray_float(img):
    img = np.asarray(img)
    if img.ndim == 3:
        img = rgb2gray(img)
    img = img.astype(np.float32)
    return img


def _overlap_regions(a, b, shift):
    dx, dy = int(shift[0]), int(shift[1])
    h, w = a.shape[:2]

    ax0 = max(0, dx)
    ay0 = max(0, dy)
    bx0 = max(0, -dx)
    by0 = max(0, -dy)

    ow = min(w - ax0, w - bx0)
    oh = min(h - ay0, h - by0)

    if ow <= 0 or oh <= 0:
        return None, None

    a_region = a[ay0:ay0 + oh, ax0:ax0 + ow]
    b_region = b[by0:by0 + oh, bx0:bx0 + ow]
    return a_region, b_region


def _mse(a, b):
    diff = a - b
    return float(np.mean(diff * diff))


def _ncc(a, b):
    num = np.sum(a * b)
    den = math.sqrt(np.sum(a * a) * np.sum(b * b))
    if den == 0:
        return -1.0
    return float(num / den)


def _search_best_shift(a, b, center, radius, metric):
    best_score = None
    best_shift = None

    for dy in range(center[1] - radius, center[1] + radius + 1):
        for dx in range(center[0] - radius, center[0] + radius + 1):
            a_reg, b_reg = _overlap_regions(a, b, (dx, dy))
            if a_reg is None:
                continue
            if metric == 'mse':
                score = _mse(a_reg, b_reg)
                better = (best_score is None) or (score < best_score)
            elif metric == 'ncc':
                score = _ncc(a_reg, b_reg)
                better = (best_score is None) or (score > best_score)

            if better:
                best_score = score
                best_shift = (dx, dy)

    if best_shift is None:
        return (int(center[0]), int(center[1]))

    return (int(best_shift[0]), int(best_shift[1]))


def find_relative_shift_pyramid(img_a, img_b, max_shift=15, metric='ncc'):
    a = _to_gray_float(img_a)
    b = _to_gray_float(img_b)

    if a.shape != b.shape:
        raise ValueError('same shape')

    h, w = a.shape[:2]

    pyr_a = [a]
    pyr_b = [b]
    while pyr_a[-1].shape[0] > 500 or pyr_a[-1].shape[1] > 500:
        prev_a = pyr_a[-1]
        prev_b = pyr_b[-1]
        new_shape = (prev_a.shape[0] // 2, prev_a.shape[1] // 2)
        next_a = resize(prev_a, new_shape, anti_aliasing=True)
        next_b = resize(prev_b, new_shape, anti_aliasing=True)
        pyr_a.append(next_a.astype(np.float32))
        pyr_b.append(next_b.astype(np.float32))

    levels = len(pyr_a)
    level_idx = levels - 1

    def scaled_max_shift(level):
        return max(1, int(math.ceil(max_shift / (2 ** (level)))))

    center = (0, 0)

    for lvl in range(level_idx, -1, -1):
        a_lvl = pyr_a[lvl]
        b_lvl = pyr_b[lvl]

        if lvl == level_idx:
            search_radius = scaled_max_shift(lvl)
            best = _search_best_shift(a_lvl, b_lvl, center=(0, 0), radius=search_radius, metric=metric)
            center = best
        else:
            center = (center[0] * 2, center[1] * 2)
            best = _search_best_shift(a_lvl, b_lvl, center=center, radius=2, metric=metric)
            center = best

    return np.array([-int(center[1]), -int(center[0])], dtype=int)



def find_absolute_shifts(
    crops,
    crop_coords,
    find_relative_shift_fn,
):
    r_crop, g_crop, b_crop = crops
    r_coord, g_coord, b_coord = crop_coords

    r_rel = find_relative_shift_fn(r_crop, g_crop)
    b_rel = find_relative_shift_fn(b_crop, g_crop)

    r_to_g = (g_coord - r_coord) + r_rel
    b_to_g = (g_coord - b_coord) + b_rel

    return r_to_g, b_to_g



def create_aligned_image(
    channels,
    channel_coords,
    r_to_g,
    b_to_g,
):
    r, g, b = channels
    r_coord, g_coord, b_coord = channel_coords

    r_pos = (r_coord + r_to_g).astype(int)
    g_pos = g_coord.astype(int)
    b_pos = (b_coord + b_to_g).astype(int)

    hr, wr = r.shape[:2]
    hg, wg = g.shape[:2]
    hb, wb = b.shape[:2]

    y0 = max(r_pos[0], g_pos[0], b_pos[0])
    x0 = max(r_pos[1], g_pos[1], b_pos[1])
    y1 = min(r_pos[0] + hr, g_pos[0] + hg, b_pos[0] + hb)
    x1 = min(r_pos[1] + wr, g_pos[1] + wg, b_pos[1] + wb)

    if y1 <= y0 or x1 <= x0:
        return np.zeros((0, 0, 3), dtype=r.dtype)

    H = y1 - y0
    W = x1 - x0

    r_y0 = y0 - r_pos[0]
    r_x0 = x0 - r_pos[1]
    r_patch = r[r_y0:r_y0 + H, r_x0:r_x0 + W]

    g_y0 = y0 - g_pos[0]
    g_x0 = x0 - g_pos[1]
    g_patch = g[g_y0:g_y0 + H, g_x0:g_x0 + W]

    b_y0 = y0 - b_pos[0]
    b_x0 = x0 - b_pos[1]
    b_patch = b[b_y0:b_y0 + H, b_x0:b_x0 + W]

    aligned_img = np.dstack([r_patch, g_patch, b_patch])

    return aligned_img


def find_relative_shift_fourier(img_a, img_b):
    a = _to_gray_float(img_a).astype(np.float32)
    b = _to_gray_float(img_b).astype(np.float32)

    if a.shape != b.shape:
        raise ValueError("img_a and img_b must have the same shape")

    a -= a.mean()
    b -= b.mean()

    fa = np.fft.fft2(a)
    fb = np.fft.fft2(b)

    R = fa * np.conj(fb)
    eps = 1e-9
    R /= (np.abs(R) + eps)

    corr = np.fft.ifft2(R)
    corr_mag = np.abs(corr)

    max_idx = np.unravel_index(np.argmax(corr_mag), corr_mag.shape)
    py, px = int(max_idx[0]), int(max_idx[1])

    H, W = corr_mag.shape
    if py > H // 2:
        dy = py - H
    else:
        dy = py
    if px > W // 2:
        dx = px - W
    else:
        dx = px

    return np.array([int(-dy), int(-dx)], dtype=int)


if __name__ == "__main__":
    import common
    import pipeline

    # Read the source image and the corresponding ground truth information
    test_path = "tests/05_unittest_align_image_pyramid_img_small_input/00"
    raw_img, (r_point, g_point, b_point) = common.read_test_data(test_path)

    # Draw the same point on each channel in the original
    # raw image using the ground truth coordinates
    visualized_img = pipeline.visualize_point(raw_img, r_point, g_point, b_point)
    common.save_image(f"gt_visualized.png", visualized_img)

    for method in ["pyramid", "fourier"]:
        # Run the whole alignment pipeline
        r_to_g, b_to_g, aligned_img = pipeline.align_image(raw_img, method)
        common.save_image(f"{method}_aligned.png", aligned_img)

        # Draw the same point on each channel in the original
        # raw image using the predicted r->g and b->g shifts
        # (Compare with gt_visualized for debugging purposes)
        r_pred = g_point - r_to_g
        b_pred = g_point - b_to_g
        visualized_img = pipeline.visualize_point(raw_img, r_pred, g_point, b_pred)

        r_error = abs(r_pred - r_point)
        b_error = abs(b_pred - b_point)
        print(f"{method}: {r_error = }, {b_error = }")

        common.save_image(f"{method}_visualized.png", visualized_img)
