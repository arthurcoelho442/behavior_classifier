import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Function to detect anomalies using moving average and standard deviation
def detect_anomalies(series, window=5, threshold=5):
    moving_avg = np.convolve(series, np.ones(window)/window, mode='valid')
    moving_std = np.array([np.std(series[i-window:i]) if i >= window else 0 for i in range(len(series))])

    # Detect anomalies where the value deviates significantly from the moving average
    anomalies = np.abs(series[window-1:] - moving_avg) > threshold * moving_std[window-1:]
    
    return np.where(anomalies)[0] + (window-1), moving_avg  # Indices of anomalies

# Load the CSV file
file_path = 'sensor-readings-with-temperature-light-humidity-every-5-minutes-at-8-locations-t.csv'  # Specify your file path here
df = pd.read_csv(file_path, parse_dates=['timestamp'])

# Sort the DataFrame by timestamp to ensure data is in chronological order
df.sort_values('timestamp', inplace=True)

# Set timestamp as the index
df.set_index('timestamp', inplace=True)

# Filter the data for a specific day (e.g., '2015-03-23')
specific_day = '2015-03-23'

# Extract just the date part from the index (timestamp)
df_day = df[df.index.date.astype(str) == specific_day]

# Detect anomalies in the average temperature (temp_avg)
indices_anomalies, moving_avg = detect_anomalies(df_day['temp_avg'])

# Plotting the data for the specific day
plt.figure(figsize=(10, 5))
plt.plot(df_day.index, df_day['temp_avg'], label="Average Temperature", marker="o", linestyle="-")
plt.plot(df_day.index[4:], moving_avg, label="Moving Average", linestyle="dashed", color="red")
plt.scatter(df_day.index[indices_anomalies], df_day['temp_avg'].iloc[indices_anomalies], color="red", label="Anomaly", zorder=3)
plt.xlabel("Time")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.title(f"Anomaly Detection in Average Temperature - {specific_day} (Change > 5°C)")
plt.xticks(rotation=45)
plt.show()
