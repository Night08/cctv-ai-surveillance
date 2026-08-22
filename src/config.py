# ============================================================
# IMAGE PROCESSING CONFIGURATION
# ============================================================

# Average frame brightness below this value
# is considered low-light.
LOW_LIGHT_THRESHOLD = 75


# Gamma correction strength.
#
# Higher value → brighter dark regions.
# 1.2 → mild enhancement
# 1.5 → moderate
# 1.8 → stronger
# 2.0 → very strong
GAMMA = 1.5


# CLAHE contrast enhancement strength.
#
# Higher value → stronger local contrast.
CLAHE_CLIP_LIMIT = 2.0


# Size of each local region used by CLAHE.
#
# 8 means an 8x8 grid of regions.
CLAHE_TILE_SIZE = 8