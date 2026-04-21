import pandas as pd
import numpy as np

df = pd.read_csv("labels.csv")
df = df.sort_values("O")  # sort by overall MOS

# Pick 20 evenly spread across the score range
indices = np.linspace(0, len(df)-1, 20).astype(int)
selected = df.iloc[indices]
print(selected[["videoname","O"]])

# Save just those filenames
selected["videoname"].to_csv("calib_videos.txt", index=False)