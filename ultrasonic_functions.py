import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.signal import find_peaks
import numpy as np

####GET HEADERS####
#Reads the header row from a CSV file using pandas.
def get_headers(filename, number_rows):
    try:
        headers = pd.read_csv(filename, nrows=number_rows)
        return headers
    except FileNotFoundError:
        print(f"Error: The file '{filename}' was not found.")
        return []
    except pd.errors.EmptyDataError:
        print(f"Warning: '{filename}' is empty.")
        return []

####PROCESS DATETIME####
def process_datetime(date_time):
    import re
    from datetime import datetime

    match = re.search(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(\.\d+)+', date_time)

    if match:
        raw_timestamp = match.group()

        # Replace extra dots in fractional seconds
        # Keep only first 6 digits for microseconds
        date_part, frac_part = raw_timestamp.split('.', 1)
        microseconds = re.sub(r'\D', '', frac_part)[:6].ljust(6, '0')

        cleaned_timestamp = f"{date_part}.{microseconds}"

        dt = datetime.strptime(cleaned_timestamp, "%Y-%m-%d %H:%M:%S.%f")

        return dt
    else:
        print("No valid timestamp found in the string.")
        return None

####BANDPASS FILTER####   
#Bandpass filter function using Butterworth filter design from scipy.signal
def bandpass_filter(data, fs, lowcut, highcut, order=4):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data)

####APPLY BANDPASS ULTRASONIC####
#Function to apply the bandpass filter by file name
def apply_bandpass_ultrasonic(df, lowcut, highcut, order, columnName):

    output_groups = []

    for file_name, group in df.groupby(columnName):

        group = group.sort_values('time').copy()

        # Compute sampling frequency per file
        dt = group['time'].diff().dropna().mean()
        fs = 1 / dt

        group['ch1_filtered'] = bandpass_filter(
            group['ch1'].values,
            fs=fs,
            lowcut=lowcut,
            highcut=highcut,
            order=order
        )

        output_groups.append(group)

    # Concatenate everything back together
    filtered_df = pd.concat(output_groups, ignore_index=True)

    return filtered_df

####DETECT ECHOES####
def detect_echoes(df,
                expected_period_sec,
                prominence,
                height=None,
                time_window=None):
    """
    expected_period_sec : approximate time between echoes (seconds)
    prominence          : required prominence to reject noise
    height              : optional minimum height
    time_window         : tuple (t_min, t_max) to restrict search
    """

    #Make a column to track whether a peak has been detected
    df = df.copy()
    df['is_peak'] = False
    df['peak_number'] = np.nan

    for file_name, group in df.groupby('file_name'):

        group = group.sort_values('time')

        # Optional time window restriction
        if time_window is not None:
            group = group[
                (group['time'] >= time_window[0]) &
                (group['time'] <= time_window[1])
            ]

        if len(group) < 5:
            continue

        # Estimate sampling frequency
        dt = group['time'].diff().dropna().mean()
        fs = 1 / dt

        # Convert expected period to samples
        min_distance = int(expected_period_sec * fs * 0.5)  # 0.5 factor for
       

        peaks, properties = find_peaks(
            group['envelope'].values,
            distance=min_distance,
            prominence=prominence,
            height=height
        )

        peak_indices = group.index[peaks]

        df.loc[peak_indices, 'is_peak'] = True
        df.loc[peak_indices, 'peak_number'] = np.arange(1, len(peaks)+1)

    return df