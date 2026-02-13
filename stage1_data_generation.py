import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Parameters
n_samples = 5000   # number of observations
n_features = 5     # number of features
time = np.arange(n_samples)

# Generate synthetic signals
feature_1 = np.sin(0.02 * time)                     # sine wave
feature_2 = np.cos(0.02 * time)                     # cosine wave
feature_3 = np.sin(0.02 * time) + np.random.normal(0, 0.1, n_samples)  # noisy sine
feature_4 = np.random.normal(0, 1, n_samples)       # random noise
feature_5 = np.sin(0.01 * time + np.pi/4)           # phase-shifted sine

# Combine into DataFrame
data = np.vstack([feature_1, feature_2, feature_3, feature_4, feature_5]).T
df = pd.DataFrame(data, columns=[f"feature_{i+1}" for i in range(n_features)])

# Add a target column (shifted version for prediction)
df["target"] = df["feature_1"].shift(-1)

# Drop last NaN row
df.dropna(inplace=True)

print(df.head())
plt.plot(df["feature_1"][:200])
plt.title("Sample Time Series Data (Feature 1)")
plt.show()
