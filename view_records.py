import numpy as np
import os

# Path to your directory
directory = "out_experiment_finer_time_slice"
#directory = "out_experiment"

# Loop through all files in the directory
for file in os.listdir(directory):
    if file.endswith("scale_free_N500_deg8_sev0.3_pi0.4_pr0.2_ss5_rep0_series.npy"):
        filepath = os.path.join(directory, file)
        print(f"\n--- {file} ---")
        data = np.load(filepath, allow_pickle=True)
        print("Type:", type(data))
        try:
            print("Shape:", data.shape)
        except AttributeError:
            # For non-array objects
            print("No shape (not a standard NumPy array).")
        print("Contents:\n", data)
