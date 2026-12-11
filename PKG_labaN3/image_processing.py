import numpy as np
from PIL import Image


def to_grayscale(img_array: np.ndarray) -> np.ndarray:
    if img_array.ndim == 2:
        return img_array.astype(np.float64)
    r, g, b = img_array[:, :, 0], img_array[:, :, 1], img_array[:, :, 2]
    return 0.299 * r + 0.587 * g + 0.114 * b


def _convolve2d(gray: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(gray, ((pad_h, pad_h), (pad_w, pad_w)), mode="reflect")
    h, w = gray.shape
    out = np.zeros((h, w), dtype=np.float64)

    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * padded[i : i + h, j : j + w]
    return out


def box_filter(img_array: np.ndarray, ksize: int = 3) -> np.ndarray:
    kernel = np.ones((ksize, ksize), dtype=np.float64) / (ksize * ksize)
    if img_array.ndim == 2:
        res = _convolve2d(img_array.astype(np.float64), kernel)
    else:
        channels = [
            _convolve2d(img_array[:, :, c].astype(np.float64), kernel)
            for c in range(3)
        ]
        res = np.stack(channels, axis=2)
    return np.clip(res, 0, 255).astype(np.uint8)


def gaussian_filter(img_array: np.ndarray, ksize: int = 5, sigma: float = 1.2) -> np.ndarray:
    ax = np.arange(-(ksize // 2), ksize // 2 + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    kernel /= np.sum(kernel)

    if img_array.ndim == 2:
        res = _convolve2d(img_array.astype(np.float64), kernel)
    else:
        channels = [
            _convolve2d(img_array[:, :, c].astype(np.float64), kernel)
            for c in range(3)
        ]
        res = np.stack(channels, axis=2)
    return np.clip(res, 0, 255).astype(np.uint8)


def global_threshold_otsu(img_array: np.ndarray) -> tuple[np.ndarray, int]:
    gray = to_grayscale(img_array).astype(np.uint8)
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total = gray.size
    prob = hist / total

    best_thresh = 0
    max_variance = -1.0

    omega_0 = 0.0
    mu_0_sum = 0.0
    mu_total = np.sum(np.arange(256) * prob)

    for t in range(256):
        omega_0 += prob[t]
        if omega_0 == 0.0:
            continue
        omega_1 = 1.0 - omega_0
        if omega_1 == 0.0:
            break

        mu_0_sum += t * prob[t]
        mu_0 = mu_0_sum / omega_0
        mu_1 = (mu_total - mu_0_sum) / omega_1

        variance = omega_0 * omega_1 * (mu_0 - mu_1) ** 2
        if variance > max_variance:
            max_variance = variance
            best_thresh = t

    binary = np.where(gray > best_thresh, 255, 0).astype(np.uint8)
    return binary, int(best_thresh)


def global_threshold_iterative(img_array: np.ndarray, eps: float = 0.5) -> tuple[np.ndarray, int]:
    gray = to_grayscale(img_array)
    t_curr = float(np.mean(gray))

    for _ in range(100):
        g1 = gray[gray > t_curr]
        g2 = gray[gray <= t_curr]
        m1 = np.mean(g1) if g1.size > 0 else 0.0
        m2 = np.mean(g2) if g2.size > 0 else 0.0
        t_next = 0.5 * (m1 + m2)
        if abs(t_next - t_curr) < eps:
            t_curr = t_next
            break
        t_curr = t_next

    thresh_int = int(round(t_curr))
    binary = np.where(gray > thresh_int, 255, 0).astype(np.uint8)
    return binary, thresh_int


def adaptive_threshold(img_array: np.ndarray, block_size: int = 15, c_const: float = 7.0) -> np.ndarray:
    if block_size % 2 == 0:
        block_size += 1

    gray = to_grayscale(img_array)
    kernel = np.ones((block_size, block_size), dtype=np.float64) / (block_size * block_size)
    local_mean = _convolve2d(gray, kernel)
    local_thresh = local_mean - c_const

    binary = np.where(gray > local_thresh, 255, 0).astype(np.uint8)
    return binary


def generate_sample_images() -> dict[str, Image.Image]:
    samples = {}

    h, w = 320, 420
    y, x = np.ogrid[:h, :w]
    clean = np.zeros((h, w, 3), dtype=np.float64)
    clean[:, :, 0] = 40
    clean[:, :, 1] = 110
    clean[:, :, 2] = 180
    circle = (x - 210) ** 2 + (y - 160) ** 2 <= 90**2
    clean[circle] = [240, 200, 60]
    rng = np.random.default_rng(42)
    noisy = np.clip(clean + rng.normal(0, 32, clean.shape), 0, 255).astype(np.uint8)
    samples["1. Тест: Зашумлённое фото (для сглаживания)"] = Image.fromarray(noisy)

    uniform = np.full((h, w), 215, dtype=np.uint8)
    uniform[70:250, 90:180] = 45
    uniform[(x - 290) ** 2 + (y - 160) ** 2 <= 65**2] = 55
    samples["2. Тест: Ровный свет (для глобального порога)"] = Image.fromarray(uniform)

    grad_bg = np.tile(np.linspace(45, 245, w, dtype=np.float64), (h, 1))
    shadow_doc = grad_bg.copy()
    for row_y in range(40, 290, 45):
        shadow_doc[row_y : row_y + 12, 35:385] -= 42
    shadow_doc = np.clip(shadow_doc, 0, 255).astype(np.uint8)
    samples["3. Тест: Тень и градиент (только адаптивный порог)"] = Image.fromarray(shadow_doc)

    return samples
