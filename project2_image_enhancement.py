import os
import math
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt

INPUT_DIR = "."
OUTPUT_DIR = "project2_outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def read_gray(name):
    path = os.path.join(INPUT_DIR, name)
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read {path}")
    return image


def read_rgb(name):
    path = os.path.join(INPUT_DIR, name)
    image_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def log_transform_loops(image):
    max_value = int(image.max())
    c = 255.0 / math.log(1.0 + max_value)
    rows, cols = image.shape
    output = np.zeros((rows, cols), dtype=np.uint8)
    for r in range(rows):
        for c_idx in range(cols):
            value = int(image[r, c_idx])
            transformed = c * math.log(1.0 + value)
            output[r, c_idx] = np.uint8(np.clip(transformed, 0, 255))
    return output


def power_law_transform_loops(image, gamma):
    rows, cols = image.shape
    output = np.zeros((rows, cols), dtype=np.uint8)
    for r in range(rows):
        for c_idx in range(cols):
            normalized = image[r, c_idx] / 255.0
            transformed = 255.0 * (normalized ** gamma)
            output[r, c_idx] = np.uint8(np.clip(transformed, 0, 255))
    return output


def average_runtime(function, *args, repeats=3):
    runtimes = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = function(*args)
        runtimes.append(time.perf_counter() - start)
    return result, float(np.mean(runtimes))


def rgb_to_hsi(image_rgb):
    image = image_rgb.astype(np.float64) / 255.0
    R = image[:, :, 0]
    G = image[:, :, 1]
    B = image[:, :, 2]
    numerator = 0.5 * ((R - G) + (R - B))
    denominator = np.sqrt((R - G) ** 2 + (R - B) * (G - B)) + 1e-8
    theta = np.arccos(np.clip(numerator / denominator, -1.0, 1.0))
    H = np.where(B <= G, theta, 2.0 * np.pi - theta) / (2.0 * np.pi)
    S = 1.0 - (3.0 * np.minimum(np.minimum(R, G), B) / (R + G + B + 1e-8))
    S = np.where((R + G + B) == 0, 0, S)
    I = (R + G + B) / 3.0
    return np.dstack((H, S, I))


def hsi_to_rgb(image_hsi):
    H = image_hsi[:, :, 0] * 2.0 * np.pi
    S = np.clip(image_hsi[:, :, 1], 0.0, 1.0)
    I = np.clip(image_hsi[:, :, 2], 0.0, 1.0)
    R = np.zeros_like(H)
    G = np.zeros_like(H)
    B = np.zeros_like(H)

    sector_1 = (H >= 0) & (H < 2.0 * np.pi / 3.0)
    B[sector_1] = I[sector_1] * (1 - S[sector_1])
    R[sector_1] = I[sector_1] * (1 + (S[sector_1] * np.cos(H[sector_1]) / (np.cos(np.pi / 3.0 - H[sector_1]) + 1e-8)))
    G[sector_1] = 3 * I[sector_1] - (R[sector_1] + B[sector_1])

    sector_2 = (H >= 2.0 * np.pi / 3.0) & (H < 4.0 * np.pi / 3.0)
    H2 = H[sector_2] - 2.0 * np.pi / 3.0
    R[sector_2] = I[sector_2] * (1 - S[sector_2])
    G[sector_2] = I[sector_2] * (1 + (S[sector_2] * np.cos(H2) / (np.cos(np.pi / 3.0 - H2) + 1e-8)))
    B[sector_2] = 3 * I[sector_2] - (R[sector_2] + G[sector_2])

    sector_3 = (H >= 4.0 * np.pi / 3.0) & (H <= 2.0 * np.pi)
    H3 = H[sector_3] - 4.0 * np.pi / 3.0
    G[sector_3] = I[sector_3] * (1 - S[sector_3])
    B[sector_3] = I[sector_3] * (1 + (S[sector_3] * np.cos(H3) / (np.cos(np.pi / 3.0 - H3) + 1e-8)))
    R[sector_3] = 3 * I[sector_3] - (G[sector_3] + B[sector_3])

    output = np.dstack((R, G, B))
    output = np.clip(output, 0.0, 1.0)
    return (output * 255).astype(np.uint8)


def save_montage(images, titles, layout, path, figsize):
    plt.figure(figsize=figsize)
    for index, (image, title) in enumerate(zip(images, titles), start=1):
        ax = plt.subplot(layout[0], layout[1], index)
        if image.ndim == 2:
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(image)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def save_hist_pair(a, b, title_a, title_b, path):
    plt.figure(figsize=(8, 3.3))
    ax1 = plt.subplot(1, 2, 1)
    ax1.hist(a.ravel(), bins=256, range=(0, 255))
    ax1.set_title(title_a, fontsize=10)
    ax1.set_xlim(0, 255)
    ax1.set_xlabel("Intensity")
    ax1.set_ylabel("Count")
    ax2 = plt.subplot(1, 2, 2)
    ax2.hist(b.ravel(), bins=256, range=(0, 255))
    ax2.set_title(title_b, fontsize=10)
    ax2.set_xlim(0, 255)
    ax2.set_xlabel("Intensity")
    ax2.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def main():
    university = read_gray("university.png")
    fourier = read_gray("fourierspectrum.pgm")
    sat_map = read_rgb("sat_map.png")
    noisy_atrium = read_gray("noisy_atrium.png")
    gammas = [0.4, 0.8, 1.5, 2.5]

    log_university, log_time_uni = average_runtime(log_transform_loops, university)
    log_fourier, log_time_four = average_runtime(log_transform_loops, fourier)
    power_uni = {g: power_law_transform_loops(university, g) for g in gammas}
    power_four = {g: power_law_transform_loops(fourier, g) for g in gammas}
    _, power_time_uni = average_runtime(power_law_transform_loops, university, 0.8)
    _, power_time_four = average_runtime(power_law_transform_loops, fourier, 0.8)

    save_montage([university, log_university] + [power_uni[g] for g in gammas],
                 ["Original university.png", "Log transform"] + [f"Power-law gamma={g}" for g in gammas],
                 (3, 2), os.path.join(OUTPUT_DIR, "task1_university_montage.png"), (7.5, 9.2))
    save_montage([fourier, log_fourier] + [power_four[g] for g in gammas],
                 ["Original fourierspectrum.pgm", "Log transform"] + [f"Power-law gamma={g}" for g in gammas],
                 (3, 2), os.path.join(OUTPUT_DIR, "task1_fourier_montage.png"), (7.5, 9.2))

    x = np.arange(2)
    width = 0.35
    plt.figure(figsize=(6.2, 3.6))
    plt.bar(x - width / 2, [log_time_uni, log_time_four], width, label="Log transform")
    plt.bar(x + width / 2, [power_time_uni, power_time_four], width, label="Power-law (gamma=0.8)")
    plt.xticks(x, ["university.png", "fourierspectrum.pgm"], fontsize=9)
    plt.ylabel("Avg runtime (s)")
    plt.title("Loop-based runtime comparison")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "task1_runtime_chart.png"), dpi=180, bbox_inches="tight")
    plt.close()

    university_eq = cv2.equalizeHist(university)
    save_montage([university, university_eq], ["Original university.png", "Histogram equalized"],
                 (1, 2), os.path.join(OUTPUT_DIR, "task2_images.png"), (7.6, 3.3))
    save_hist_pair(university, university_eq, "Input histogram", "Equalized histogram",
                   os.path.join(OUTPUT_DIR, "task2_histograms.png"))

    rgb_eq = np.dstack([cv2.equalizeHist(sat_map[:, :, c]) for c in range(3)])
    hsi = rgb_to_hsi(sat_map)
    Ieq = cv2.equalizeHist((hsi[:, :, 2] * 255).astype(np.uint8)) / 255.0
    hsi2 = hsi.copy()
    hsi2[:, :, 2] = Ieq
    hsi_eq = hsi_to_rgb(hsi2)
    diff = cv2.absdiff(rgb_eq, hsi_eq)

    save_montage([sat_map, rgb_eq, hsi_eq, diff],
                 ["Original sat_map.png", "RGB equalization (each channel)", "HSI equalization (I only)",
                  "Absolute difference image"],
                 (2, 2), os.path.join(OUTPUT_DIR, "task3_montage.png"), (10, 6.4))

    plt.figure(figsize=(8, 3.3))
    ax = plt.subplot(1, 2, 1)
    ax.hist(sat_map.reshape(-1, 3), bins=256, range=(0, 255), histtype="step", label=["R", "G", "B"])
    ax.set_title("Original RGB histograms", fontsize=10)
    ax.set_xlim(0, 255)
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Count")
    ax.legend(fontsize=7)
    ax = plt.subplot(1, 2, 2)
    ax.hist(rgb_eq.reshape(-1, 3), bins=256, range=(0, 255), histtype="step", label=["R", "G", "B"])
    ax.set_title("RGB-equalized histograms", fontsize=10)
    ax.set_xlim(0, 255)
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Count")
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "task3_rgb_histograms.png"), dpi=180, bbox_inches="tight")
    plt.close()

    save_hist_pair((hsi[:, :, 2] * 255).astype(np.uint8), (hsi2[:, :, 2] * 255).astype(np.uint8),
                   "Original HSI intensity histogram", "Equalized intensity histogram",
                   os.path.join(OUTPUT_DIR, "task3_hsi_intensity_hist.png"))

    avgf = {k: cv2.blur(noisy_atrium, (k, k)) for k in [3, 5, 7]}
    medf = {k: cv2.medianBlur(noisy_atrium, k) for k in [3, 5, 7]}

    save_montage([noisy_atrium, avgf[3], avgf[5], avgf[7]],
                 ["Original noisy_atrium.png", "Average 3x3", "Average 5x5", "Average 7x7"],
                 (2, 2), os.path.join(OUTPUT_DIR, "task4_average_montage.png"), (10, 6.5))
    save_montage([noisy_atrium, medf[3], medf[5], medf[7]],
                 ["Original noisy_atrium.png", "Median 3x3", "Median 5x5", "Median 7x7"],
                 (2, 2), os.path.join(OUTPUT_DIR, "task5_median_montage.png"), (10, 6.5))
    save_montage([avgf[3], medf[3], avgf[5], medf[5], avgf[7], medf[7]],
                 ["Average 3x3", "Median 3x3", "Average 5x5", "Median 5x5", "Average 7x7", "Median 7x7"],
                 (3, 2), os.path.join(OUTPUT_DIR, "task5_avg_vs_median_montage.png"), (8.5, 8.5))

    crop = (slice(180, 420), slice(300, 620))
    save_montage([noisy_atrium[crop], avgf[3][crop], medf[3][crop], avgf[7][crop], medf[7][crop]],
                 ["Original crop", "Average 3x3", "Median 3x3", "Average 7x7", "Median 7x7"],
                 (2, 3), os.path.join(OUTPUT_DIR, "task5_crop_comparison.png"), (9, 5.4))


if __name__ == "__main__":
    main()
