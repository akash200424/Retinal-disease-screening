import cv2
import numpy as np


# -------- Blur Detection --------
def blur_score(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


# -------- Brightness Detection --------
def brightness_score(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.mean(gray)


# -------- Noise Detection --------
def noise_score(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    noise_level = np.std(gray)
    return noise_level


# -------- Uneven Illumination Detection --------
def illumination_score(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    center = gray[h // 4:3 * h // 4, w // 4:3 * w // 4]
    center_mean = np.mean(center)
    global_mean = np.mean(gray)
    return abs(center_mean - global_mean)


# -------- Gamma Correction --------
def gamma_correction(image, gamma=1.5):
    invGamma = 1.0 / gamma
    table = np.array([
        ((i / 255.0) ** invGamma) * 255
        for i in np.arange(0, 256)
    ]).astype("uint8")
    return cv2.LUT(image, table)


# -------- Noise Removal --------
def remove_noise(image):
    denoised = cv2.medianBlur(image, 3)
    return denoised


# -------- Illumination Correction --------
def correct_illumination(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    background = cv2.GaussianBlur(gray, (51, 51), 0)
    corrected = cv2.subtract(gray, background)
    corrected = cv2.normalize(corrected, None, 0, 255, cv2.NORM_MINMAX)
    corrected = cv2.cvtColor(corrected, cv2.COLOR_GRAY2RGB)
    return corrected


# -------- CLAHE Enhancement --------
def enhance_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    return enhanced


# -------- Full Quality Pipeline --------
def quality_pipeline(image_path,
                     blur_threshold=100,
                     brightness_threshold=60,
                     noise_threshold=25,
                     illumination_threshold=20):

    image = cv2.imread(image_path)
    if image is None:
        return None

    # -------- Blur Detection (FIX: was missing!) --------
    blur = blur_score(image)
    if blur < blur_threshold:
        return None  # Reject blurry images

    # -------- Brightness Detection --------
    brightness = brightness_score(image)
    if brightness < brightness_threshold:
        image = gamma_correction(image, gamma=1.5)

    # -------- Noise Detection --------
    noise = noise_score(image)
    if noise > noise_threshold:
        image = remove_noise(image)

    # -------- Uneven Illumination Detection --------
    illumination = illumination_score(image)
    if illumination > illumination_threshold:
        image = correct_illumination(image)
    else:
        # Convert to RGB for consistency
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # -------- CLAHE Enhancement --------
    enhanced = enhance_image(image)
    return enhanced
