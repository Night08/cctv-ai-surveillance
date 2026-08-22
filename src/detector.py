from ultralytics import YOLO


# ============================================================
# LOAD YOLO MODEL
# ============================================================

# YOLO11n = lightweight YOLO11 model.
#
# The first time this runs, Ultralytics will download
# the pretrained model weights automatically.
#
# The model is pretrained on the COCO dataset and can
# detect common objects such as:
#
#   person
#   car
#   bicycle
#   motorcycle
#   bus
#   truck
#   dog
#   cat
#   backpack
#   etc.
#



# ==================================================
# YOLO MODEL CONFIGURATION
# ==================================================

# ==================================================
# YOLO MODEL CONFIGURATION
# ==================================================

# --------------------------------------------------
# YOLO MODEL
# --------------------------------------------------
#
# Current model:
#     yolo26s.pt
#
# "s" (small) provides better detection capability
# than the nano model, but requires more computation.
#
# Models we can test:
#
#     yolo26n.pt  → Nano
#         Fastest and lightest.
#         Best for CPU / real-time performance.
#
#     yolo26s.pt  → Small
#         Better accuracy than nano.
#         Slower, but a reasonable balance for us.
#
#     yolo26m.pt  → Medium
#         Better accuracy again.
#         Significantly slower on CPU.
#
#     yolo26l.pt  → Large
#         Higher model capacity.
#         Very expensive for CPU inference.
#
#     yolo26x.pt  → Extra Large
#         Highest capacity.
#         NOT recommended for our CPU-only prototype.
#
# We will benchmark n vs s first rather than assuming
# that the largest model is automatically the best.
#
MODEL_PATH = "yolo26s.pt"


# --------------------------------------------------
# IMAGE SIZE
# --------------------------------------------------
#
# Input resolution used by YOLO.
#
# Larger resolution:
#     ↑ Better chance of detecting small/distant objects
#     ↓ Lower FPS
#     ↓ Higher CPU usage
#
# Values we can test:
#
#     640
#         Fastest / baseline.
#
#     768
#         Moderate increase in resolution.
#
#     960
#         Better for small/distant objects.
#         More expensive on CPU.
#
#     1280
#         Potentially better for very small objects,
#         but likely too slow for our CPU-only system.
#
# Since our laptop has NO GPU, start with 640 or 768
# and benchmark 960 only if the FPS remains usable.
#
IMAGE_SIZE = 960


# --------------------------------------------------
# CONFIDENCE THRESHOLD
# --------------------------------------------------
#
# Minimum confidence required for YOLO to keep
# a detection.
#
# Higher confidence:
#     ↓ Fewer detections
#     ↓ False positives
#
# Lower confidence:
#     ↑ More possible detections
#     ↑ Chance of detecting weak/small objects
#     ↑ False positives
#
# Values we can test:
#
#     0.50
#         Strict detection.
#         Fewer weak detections.
#
#     0.30
#         Moderate filtering.
#
#     0.25
#         Good general-purpose baseline.
#
#     0.20
#         More sensitive to weaker detections.
#
#     0.15
#         Very sensitive.
#         May produce many false positives.
#
# For small/distant CCTV objects, 0.20 is a good
# value to test first.
#
CONFIDENCE = 0.20


# --------------------------------------------------
# IoU THRESHOLD
# --------------------------------------------------
#
# IoU = Intersection over Union.
#
# It measures how much two detection boxes overlap.
#
# YOLO uses this during Non-Maximum Suppression (NMS)
# to decide which overlapping detections to keep.
#
# Lower IoU:
#     More aggressive removal of overlapping boxes.
#
# Higher IoU:
#     Allows more overlapping boxes to remain.
#
# Values we can test:
#
#     0.50
#         More aggressive filtering.
#
#     0.60
#         Moderate filtering.
#
#     0.70
#         Current settings.
#
#     0.80
#         Allows more overlapping detections.
#
# IMPORTANT:
# IoU is NOT a direct "small object detection quality"
# setting. It mainly affects overlapping detections.
#
IOU_THRESHOLD = 0.7


# ==================================================
# CPU-ONLY NOTE
# ==================================================
#
# Our laptop does NOT have a GPU.
#
# Therefore:
#
#     CPU inference
#         ↓
#     Higher IMAGE_SIZE
#         ↓
#     More computation
#         ↓
#     Lower FPS
#
# We should therefore benchmark configurations instead
# of simply choosing the largest model/resolution.
#
# Recommended testing order:
#
#     1. yolo26n + 640
#     2. yolo26s + 640
#     3. yolo26s + 768
#     4. yolo26s + 960
#
# We can then compare:
#
#     Detection quality
#     Small-object detection
#     False positives
#     Processing FPS
#
# Later, if small/distant objects are still missed,
# we can investigate tiled/sliced inference (SAHI).
#
# SAHI can improve small-object detection by running
# detection on smaller portions of a high-resolution
# frame, but it requires additional inference work and
# is therefore expensive on a CPU.
#
# ==================================================





# Load the model once when the application starts.
#
# IMPORTANT:
# Do NOT load YOLO inside detect_objects().
# Loading it for every frame would be extremely slow.

model = YOLO(MODEL_PATH)


# ==================================================
# OBJECT DETECTION
# ==================================================

def detect_objects(frame):

    # Run YOLO on the processed CCTV frame.
    #
    # imgsz:
    #     Input resolution used by the model.
    #
    # conf:
    #     Minimum detection confidence.
    #
    # iou:
    #     Threshold used when filtering overlapping
    #     detections.
    #
    # verbose=False:
    #     Prevent YOLO from printing information
    #     for every frame in the terminal.

    results = model.predict(
        source=frame,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        iou=IOU_THRESHOLD,
        verbose=False
    )

    return results