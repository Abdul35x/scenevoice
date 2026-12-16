"""Frame quality gate for the SceneVoice pipeline.

Checks a single camera frame before it is sent to the VLM. A frame that is
too dark, too bright or too blurry wastes a slow model call and can produce
a confident description of almost nothing, so the gate rejects it early and
hands back a short spoken advice string the client can play straight away,
for example "too dark, add light".

Only PIL and numpy are used. The blur score is the variance of the Laplacian,
computed by convolving the greyscale frame with the standard 4-neighbour
Laplacian kernel. Exposure is judged from the mean luminance plus the
fraction of pixels crushed to near black or blown to near white.

Thresholds were calibrated on the project image set (repo/assets and
repo/data/d3_dev/images) against deliberately blurred, darkened and
brightened variants. See results/stage3_frame_gate/CALIBRATION.md for the
full table. They are tuned to that set and are not claimed to generalise to
other cameras or scenes without a fresh calibration.
"""
import io

import numpy as np
from PIL import Image

# Calibrated on the project image set, Stage 3. Clean blur scores ran from
# 35.2 up, blurred variants (Gaussian radius 3 and 8) scored 4.7 or less.
BLUR_SCORE_MIN = 15.0
# Clean mean luminance ran from 36.2 up, frames darkened by a factor of 0.2
# scored 29.5 or less.
DARK_MEAN_MAX = 32.0
# Safety net: a frame that is almost entirely crushed to black is unusable
# even if one bright corner lifts the mean. No calibration image came close
# to this fraction (clean maximum 0.36), so it changes no verdict there.
DARK_BLACK_FRACTION = 0.85
# Clean near-white fractions ran to 0.16 at most, frames brightened by a
# factor of 3 mostly scored 0.33 or more. One brightened frame (a night
# street) kept a low near-white fraction of 0.11 because its bright areas
# are single-channel colour, but its mean reached 192.9 while no clean
# frame passed 147.6, so a high mean is a second trigger.
BRIGHT_WHITE_FRACTION = 0.30
BRIGHT_MEAN_MIN = 190.0

NEAR_BLACK_LEVEL = 10
NEAR_WHITE_LEVEL = 245

ADVICE_OK = None
ADVICE_DARK = "too dark, add light"
ADVICE_BRIGHT = "too bright, turn away from the light"
ADVICE_BLURRY = "too blurry, hold steady"

_LAPLACIAN_KERNEL = np.array([[0.0, 1.0, 0.0],
                              [1.0, -4.0, 1.0],
                              [0.0, 1.0, 0.0]])


def _to_grey_array(image):
    """Accept raw image bytes or a PIL Image, return a float greyscale array."""
    if isinstance(image, (bytes, bytearray)):
        image = Image.open(io.BytesIO(bytes(image)))
    if not isinstance(image, Image.Image):
        raise TypeError("check_frame expects image bytes or a PIL Image")
    return np.asarray(image.convert("L"), dtype=np.float64)


def _convolve2d(array, kernel):
    """Plain 2D convolution with edge padding, built from numpy shifts."""
    pad_h, pad_w = kernel.shape[0] // 2, kernel.shape[1] // 2
    padded = np.pad(array, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")
    out = np.zeros_like(array)
    for i in range(kernel.shape[0]):
        for j in range(kernel.shape[1]):
            if kernel[i, j] != 0.0:
                out += kernel[i, j] * padded[i:i + array.shape[0],
                                             j:j + array.shape[1]]
    return out


def blur_score(grey):
    """Variance of the Laplacian response. Higher means sharper."""
    return float(np.var(_convolve2d(grey, _LAPLACIAN_KERNEL)))


def exposure_stats(grey):
    """Mean luminance and the near-black and near-white pixel fractions."""
    return {
        "mean_luminance": float(np.mean(grey)),
        "frac_near_black": float(np.mean(grey <= NEAR_BLACK_LEVEL)),
        "frac_near_white": float(np.mean(grey >= NEAR_WHITE_LEVEL)),
    }


def check_frame(image):
    """Judge one frame. `image` is raw image bytes or a PIL Image.

    Returns a dict with:
      status: "ok", "too_dark", "too_bright" or "too_blurry"
      ok: True only when status is "ok"
      advice: spoken advice string for the user, or None when ok
      blur_score, mean_luminance, frac_near_black, frac_near_white:
          the measured values behind the verdict
      thresholds: the threshold values the verdict was made against

    Exposure is checked before blur, so a black frame reports too_dark
    rather than too_blurry even though it has no sharpness either.
    """
    grey = _to_grey_array(image)
    stats = exposure_stats(grey)
    score = blur_score(grey)

    if (stats["mean_luminance"] < DARK_MEAN_MAX
            or stats["frac_near_black"] >= DARK_BLACK_FRACTION):
        status, advice = "too_dark", ADVICE_DARK
    elif (stats["frac_near_white"] >= BRIGHT_WHITE_FRACTION
            or stats["mean_luminance"] >= BRIGHT_MEAN_MIN):
        status, advice = "too_bright", ADVICE_BRIGHT
    elif score < BLUR_SCORE_MIN:
        status, advice = "too_blurry", ADVICE_BLURRY
    else:
        status, advice = "ok", ADVICE_OK

    return {
        "status": status,
        "ok": status == "ok",
        "advice": advice,
        "blur_score": score,
        "mean_luminance": stats["mean_luminance"],
        "frac_near_black": stats["frac_near_black"],
        "frac_near_white": stats["frac_near_white"],
        "thresholds": {
            "blur_score_min": BLUR_SCORE_MIN,
            "dark_mean_max": DARK_MEAN_MAX,
            "dark_black_fraction": DARK_BLACK_FRACTION,
            "bright_white_fraction": BRIGHT_WHITE_FRACTION,
            "bright_mean_min": BRIGHT_MEAN_MIN,
        },
    }
