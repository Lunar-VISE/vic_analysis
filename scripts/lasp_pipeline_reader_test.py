from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vic_analysis.read.lv_pipeline import read_l0_pipeline_file

az_pos_vals: list[int] = []
for i in Path(
    "F:/panorama_testing/vic_pano2_100626_90degrees/single_band_splits/"
).iterdir():
    file = read_l0_pipeline_file(i)
    az_pos_vals.extend([i.azimuth_position for i in file.metadata])

az_pos_arr = np.asarray(az_pos_vals)
middle_pos = np.percentile(az_pos_arr, 50)

TOTAL_PANO_DEGREES = 115
deg_per_step = TOTAL_PANO_DEGREES / (az_pos_arr.max() - az_pos_arr.min())
print(deg_per_step)
az_pos_arr = (az_pos_arr - middle_pos) * deg_per_step

plt.plot(az_pos_arr, color="k", linestyle="", marker="o")
plt.ylabel("Azimuth in Degrees")
plt.show()
