import cv2
import numpy as np

from config import (
    # Average frame brightness
    LOW_LIGHT_THRESHOLD,
    # Gamma correction strength.
    GAMMA,
    # CLAHE contrast enhancement strength.
    CLAHE_CLIP_LIMIT,
    # Size of each local region used by CLAHE.
    CLAHE_TILE_SIZE
)

# ============================================================
# LOW-LIGHT CONFIGURATION
# ============================================================

# Average grayscale brightness below this value
# will be considered a low-light scene.
#
# This is NOT a universal value.
# We can tune it later using actual CCTV footage.
LOW_LIGHT_THRESHOLD = 60


# ============================================================
# 1. DETECT LOW-LIGHT FRAME
# ============================================================

def is_low_light(frame):
    """
    Determine whether the current frame is too dark.

    Parameters:
        frame:
            Current video frame received from OpenCV.

    Returns:
        True  -> frame is considered low-light
        False -> frame has sufficient brightness
    """

    # Convert the BGR frame into grayscale.
    #
    # Grayscale gives us one brightness value per pixel,
    # which makes it easier to calculate the overall
    # brightness of the frame.
    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # Calculate the average brightness.
    #
    # Example:
    #
    # 120 -> relatively bright
    # 30  -> very dark
    brightness = gray.mean()

    # Return True if the frame is below
    # our low-light threshold.
    return brightness < LOW_LIGHT_THRESHOLD


# ============================================================
# 2. GAMMA CORRECTION
# ============================================================

def apply_gamma_correction(frame):
    """
    Brighten a dark image using Gamma Correction.

    Gamma > 1:
        Brightens the image.

    Gamma < 1:
        Darkens the image.

    Parameters:
        frame:
            Input BGR image.

        gamma:
            Strength of gamma correction.

    Returns:
        Gamma-corrected image.
    """

    # Create a lookup table so that we don't have
    # to perform the mathematical operation on
    # every pixel individually.
    #
    # This makes the operation very fast.
    lookup_table = np.array(
        [
            ((i / 255.0) ** (1.0 / GAMMA)) * 255
            for i in np.arange(0, 256)
        ],
        dtype=np.uint8
    )

    # Apply the lookup table to every pixel.
    enhanced_frame = cv2.LUT(
        frame,
        lookup_table
    )

    return enhanced_frame


# ============================================================
# 3. CLAHE
# ============================================================

def apply_clahe(frame):
    """
    Improve local contrast using CLAHE.

    CLAHE = Contrast Limited Adaptive Histogram
            Equalization.

    It is particularly useful when different areas
    of the image have different lighting conditions.
    """

    # Convert BGR → LAB.
    #
    # LAB separates lightness from color information.
    lab = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2LAB
    )

    # Separate:
    #
    # L = Lightness
    # A = Color component
    # B = Color component
    l, a, b = cv2.split(lab)

    # Create the CLAHE processor.
    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP_LIMIT,
        tileGridSize=(
            CLAHE_TILE_SIZE,
            CLAHE_TILE_SIZE
        )
    )

    # Apply CLAHE ONLY to the lightness channel.
    #
    # This is important because we don't want to
    # unnecessarily modify the colors.
    enhanced_l = clahe.apply(l)

    # Put the enhanced lightness channel
    # back together with the original color channels.
    enhanced_lab = cv2.merge(
        (enhanced_l, a, b)
    )

    # Convert LAB → BGR.
    enhanced_frame = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2BGR
    )

    return enhanced_frame


# ============================================================
# 4. COMPLETE LOW-LIGHT ENHANCEMENT
# ============================================================

def enhance_low_light(frame):
    """
    Enhance a low-light RGB frame.

    Pipeline:

        Dark frame
            ↓
        Gamma Correction
            ↓
        CLAHE
            ↓
        Enhanced frame
    """

    # First brighten the overall image.
    gamma_frame = apply_gamma_correction(frame)

    # Then improve local contrast/details.
    enhanced_frame = apply_clahe(
        gamma_frame
    )

    return enhanced_frame


# ============================================================
# 5. MAIN RGB FRAME PROCESSOR
# ============================================================

def process_frame(frame):
    """
    Decide whether the frame needs enhancement. Process a normal RGB CCTV frame.

    Normal frame:
        Return original frame.

    Dark frame:
        Apply Gamma + CLAHE.

    Returns:
        processed_frame
        low_light
        brightness
    """


    # Convert frame to grayscale to calculate
    # its average brightness.
    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # Average pixel intensity.
    #
    # 0   = completely black
    # 255 = completely white
    brightness = gray.mean()


    # Determine whether the current frame is too dark.
    low_light = is_low_light(frame)

    if low_light:

        # Enhance only when necessary.
        # Dark frame:
        # Apply Gamma + CLAHE.
        processed_frame = enhance_low_light(frame)

    else:

        # Don't unnecessarily modify a good-quality daytime frame.
        # Good lighting:
        # Keep the original frame.
        processed_frame = frame

    return processed_frame, low_light, brightness


# ============================================================
# 6. THERMAL FRAME PROCESSING
# ============================================================

def process_thermal_frame(frame):
    """
    Basic preprocessing for a thermal camera frame.

    NOTE:
    This is NOT thermal object detection.

    It only prepares the thermal image for display
    and future thermal-model processing.
    """

    # If the thermal camera provides a multi-channel
    # image, convert it to grayscale.
    if len(frame.shape) == 3:

        thermal_gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

    else:

        thermal_gray = frame

    # Normalize the thermal values into the
    # standard 0-255 range.
    thermal_normalized = cv2.normalize(
        thermal_gray,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return thermal_normalized