import base64
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

try:
    import tensorflow as tf
except Exception:
    tf = None


CANVAS_SIZE = 512


@dataclass
class ComparisonResult:
    aligned: np.ndarray
    overlay: np.ndarray
    issues: list[dict]
    error_percent: float
    structure_score: float
    model_used: bool


def load_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def decode_data_url(data_url: str) -> np.ndarray:
    if "," not in data_url:
        raise ValueError("Invalid image payload.")
    encoded = data_url.split(",", 1)[1]
    image_bytes = base64.b64decode(encoded)
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode image.")
    return frame


def encode_image(image: np.ndarray) -> str:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Could not encode image.")
    return "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode("utf-8")


def resize_to_canvas(image: np.ndarray, size: int = CANVAS_SIZE) -> np.ndarray:
    height, width = image.shape[:2]
    scale = size / max(height, width)
    resized = cv2.resize(
        image,
        (max(1, int(width * scale)), max(1, int(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    y = (size - resized.shape[0]) // 2
    x = (size - resized.shape[1]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def crop_to_content(image: np.ndarray, pad: int = 18) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY_INV)
    coords = cv2.findNonZero(mask)
    if coords is None:
        return image
    x, y, w, h = cv2.boundingRect(coords)
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(image.shape[1], x + w + pad)
    y2 = min(image.shape[0], y + h + pad)
    return image[y1:y2, x1:x2]


def binarize(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return binary


def align_sketch(reference: np.ndarray, sketch: np.ndarray) -> np.ndarray:
    reference = resize_to_canvas(crop_to_content(reference))
    sketch = crop_to_content(sketch)
    candidate_angles = (0, 90, 180, 270)
    best_image = resize_to_canvas(sketch)
    best_score = -1.0

    for angle in candidate_angles:
        if angle == 0:
            rotated = sketch.copy()
        elif angle == 90:
            rotated = cv2.rotate(sketch, cv2.ROTATE_90_CLOCKWISE)
        elif angle == 180:
            rotated = cv2.rotate(sketch, cv2.ROTATE_180)
        else:
            rotated = cv2.rotate(sketch, cv2.ROTATE_90_COUNTERCLOCKWISE)

        candidate = resize_to_canvas(rotated)
        ref_mask = binarize(reference)
        sketch_mask = binarize(candidate)
        orb = cv2.ORB_create(2500)
        ref_kp, ref_des = orb.detectAndCompute(ref_mask, None)
        sketch_kp, sketch_des = orb.detectAndCompute(sketch_mask, None)

        if ref_des is not None and sketch_des is not None and len(ref_kp) >= 8 and len(sketch_kp) >= 8:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            matches = matcher.knnMatch(sketch_des, ref_des, k=2)
            good = [m for m, n in matches if m.distance < 0.78 * n.distance]
            if len(good) >= 8:
                src = np.float32([sketch_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                dst = np.float32([ref_kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                matrix, _ = cv2.estimateAffinePartial2D(
                    src,
                    dst,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=4.0,
                    maxIters=4000,
                )
                if matrix is not None:
                    warped = cv2.warpAffine(
                        candidate,
                        matrix,
                        (reference.shape[1], reference.shape[0]),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=(255, 255, 255),
                    )
                    warped_mask = binarize(warped)
                    intersection = cv2.countNonZero(cv2.bitwise_and(ref_mask, warped_mask))
                    union = max(1, cv2.countNonZero(cv2.bitwise_or(ref_mask, warped_mask)))
                    score = intersection / union
                    if score > best_score:
                        best_score = score
                        best_image = warped

        try:
            ref_float = ref_mask.astype(np.float32) / 255.0
            sketch_float = sketch_mask.astype(np.float32) / 255.0
            warp = np.eye(2, 3, dtype=np.float32)
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6)
            _, warp = cv2.findTransformECC(
                ref_float,
                sketch_float,
                warp,
                cv2.MOTION_EUCLIDEAN,
                criteria,
            )
            warped = cv2.warpAffine(
                candidate,
                warp,
                (reference.shape[1], reference.shape[0]),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(255, 255, 255),
            )
            warped_mask = binarize(warped)
            intersection = cv2.countNonZero(cv2.bitwise_and(ref_mask, warped_mask))
            union = max(1, cv2.countNonZero(cv2.bitwise_or(ref_mask, warped_mask)))
            score = intersection / union
            if score > best_score:
                best_score = score
                best_image = warped
        except cv2.error:
            pass

    return best_image


def classify_issue(extra_pixels: int, missing_pixels: int, w: int, h: int) -> str:
    total = max(1, extra_pixels + missing_pixels)
    if missing_pixels > extra_pixels * 1.3 and missing_pixels / total > 0.58:
        return "missing stroke"
    if extra_pixels > missing_pixels * 1.3 and extra_pixels / total > 0.58:
        return "extra stroke"
    aspect = w / max(h, 1)
    if aspect > 4 or aspect < 0.25:
        return "line distortion"
    return "shape mismatch"


def build_issue_mask(reference_mask: np.ndarray, aligned_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref_distance = cv2.distanceTransform(cv2.bitwise_not(reference_mask), cv2.DIST_L2, 3)
    aligned_distance = cv2.distanceTransform(cv2.bitwise_not(aligned_mask), cv2.DIST_L2, 3)

    missing = cv2.bitwise_and(reference_mask, np.uint8(aligned_distance > 7) * 255)
    extra = cv2.bitwise_and(aligned_mask, np.uint8(ref_distance > 7) * 255)
    issue_mask = cv2.bitwise_or(missing, extra)

    kernel = np.ones((5, 5), np.uint8)
    issue_mask = cv2.morphologyEx(issue_mask, cv2.MORPH_CLOSE, kernel)
    issue_mask = cv2.dilate(issue_mask, kernel, iterations=1)
    return issue_mask, missing


def compute_global_mismatch(reference_mask: np.ndarray, aligned_mask: np.ndarray) -> float:
    only_reference = cv2.bitwise_and(reference_mask, cv2.bitwise_not(aligned_mask))
    only_sketch = cv2.bitwise_and(aligned_mask, cv2.bitwise_not(reference_mask))
    symmetric_diff = cv2.countNonZero(only_reference) + cv2.countNonZero(only_sketch)
    active_union = cv2.countNonZero(cv2.bitwise_or(reference_mask, aligned_mask))
    if active_union == 0:
        return 0.0
    return float(symmetric_diff / active_union)


def prepare_model_tensor(mask: np.ndarray) -> np.ndarray:
    tensor = cv2.resize(mask, (160, 160), interpolation=cv2.INTER_AREA).astype("float32") / 255.0
    tensor = np.stack([tensor, tensor, tensor], axis=-1)
    return np.expand_dims(tensor, axis=0)


def load_similarity_model(path: Path | None):
    if path is None or not path.exists() or tf is None:
        return None
    return tf.keras.models.load_model(path, compile=False, safe_mode=False)


def score_structure(reference_mask: np.ndarray, aligned_mask: np.ndarray, similarity_model) -> tuple[float, bool]:
    if similarity_model is None:
        intersection = cv2.bitwise_and(reference_mask, aligned_mask)
        union = cv2.bitwise_or(reference_mask, aligned_mask)
        score = cv2.countNonZero(intersection) / max(1, cv2.countNonZero(union))
        return float(score), False

    left = prepare_model_tensor(reference_mask)
    right = prepare_model_tensor(aligned_mask)
    score = float(np.squeeze(similarity_model.predict([left, right], verbose=0)))
    return score, True


def compare_sketches(
    reference: np.ndarray,
    sketch: np.ndarray,
    similarity_model=None,
) -> ComparisonResult:
    reference_canvas = resize_to_canvas(reference)
    aligned = align_sketch(reference_canvas, sketch)
    ref_mask = binarize(reference_canvas)
    aligned_mask = binarize(aligned)
    issue_mask, missing_mask = build_issue_mask(ref_mask, aligned_mask)

    contours, _ = cv2.findContours(issue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    overlay = np.full_like(aligned, 255)
    ref_contours, _ = cv2.findContours(ref_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, ref_contours, -1, (0, 0, 0), thickness=2, lineType=cv2.LINE_AA)
    issues: list[dict] = []
    error_area = 0.0
    min_area = max(140, int(reference_canvas.shape[0] * reference_canvas.shape[1] * 0.00055))

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        roi_issue = issue_mask[y : y + h, x : x + w]
        roi_missing = missing_mask[y : y + h, x : x + w]
        missing_pixels = int(cv2.countNonZero(roi_missing))
        extra_pixels = int(cv2.countNonZero(roi_issue)) - missing_pixels
        label = classify_issue(extra_pixels, missing_pixels, w, h)

        cv2.drawContours(overlay, [contour], -1, (0, 0, 255), thickness=3, lineType=cv2.LINE_AA)
        issues.append({"label": label, "box": [int(x), int(y), int(x + w), int(y + h)]})
        error_area += area

    structure_score, model_used = score_structure(ref_mask, aligned_mask, similarity_model)
    global_mismatch = compute_global_mismatch(ref_mask, aligned_mask)
    if structure_score >= 0.75 and global_mismatch <= 0.12:
        issues = []
        error_area = 0.0
        overlay = np.full_like(aligned, 255)
        cv2.drawContours(overlay, ref_contours, -1, (0, 0, 0), thickness=2, lineType=cv2.LINE_AA)
    if not issues and structure_score < 0.45:
        issues.append(
            {
                "label": "drawing is too different from the reference",
                "box": [0, 0, int(reference_canvas.shape[1]), int(reference_canvas.shape[0])],
            }
        )
        cv2.rectangle(
            overlay,
            (8, 8),
            (reference_canvas.shape[1] - 8, reference_canvas.shape[0] - 8),
            (0, 0, 255),
            6,
            lineType=cv2.LINE_AA,
        )
        error_area = max(error_area, reference_canvas.shape[0] * reference_canvas.shape[1] * 0.18)
    total_area = reference_canvas.shape[0] * reference_canvas.shape[1]
    localized_percent = 100.0 * error_area / max(1, total_area)
    mismatch_percent = 100.0 * global_mismatch
    score_penalty_percent = 100.0 * max(0.0, 1.0 - structure_score)
    if structure_score < 0.15:
        error_percent = max(localized_percent, mismatch_percent, score_penalty_percent)
    elif structure_score < 0.35:
        error_percent = max(localized_percent, mismatch_percent * 0.9, score_penalty_percent * 0.85)
    else:
        error_percent = max(localized_percent, mismatch_percent * 0.75)
    error_percent = min(100.0, error_percent)
    return ComparisonResult(
        aligned=aligned,
        overlay=overlay,
        issues=issues,
        error_percent=round(float(error_percent), 2),
        structure_score=round(float(structure_score), 4),
        model_used=model_used,
    )
