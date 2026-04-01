#!/usr/bin/env python
"""
Task 5: Time-Window Based Fare Trend Prediction using scikit-learn (alternative to PySpark)
This version avoids the Windows/Java compatibility issues with Spark
"""
import os
import json
import sys
import socket
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression
import pickle
from pathlib import Path

# Create models directory if it doesn't exist
Path("models").mkdir(exist_ok=True)

MODEL_PATH = "models/fare_trend_model_v2_sklearn.pkl"
TRAINING_DATA_PATH = "training-dataset.csv"

# --- PART 1: MODEL TRAINING (Offline) ---
print("\n" + "="*60)
print("[Task 5] Time-Window Based Fare Trend Prediction")
print("="*60)

if not os.path.exists(MODEL_PATH):
    print(f"\n[Training Phase] Training new model with feature engineering using {TRAINING_DATA_PATH}...")
    
    # Load training data
    print("  - Loading training data...")
    df = pd.read_csv(TRAINING_DATA_PATH)
    print(f"    Loaded {len(df)} rows")
    
    # Convert columns
    print("  - Preprocessing data...")
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['fare_amount'] = pd.to_numeric(df['fare_amount'], errors='coerce')
    df = df.dropna(subset=['fare_amount'])
    
    # Create 5-minute time windows
    print("  - Creating 5-minute time windows...")
    df['window'] = df['timestamp'].dt.floor('5min')
    
    # Aggregate by window - calculate average fare
    windowed_df = df.groupby('window').agg({
        'fare_amount': 'mean'
    }).reset_index()
    windowed_df.columns = ['window_start', 'avg_fare']
    
    print(f"    Created {len(windowed_df)} windows")
    
    # Extract temporal features from window start time
    print("  - Engineering temporal features...")
    windowed_df['hour_of_day'] = windowed_df['window_start'].dt.hour
    windowed_df['minute_of_hour'] = windowed_df['window_start'].dt.minute
    
    # Create feature matrix and target
    X = windowed_df[['hour_of_day', 'minute_of_hour']].values.astype(float)
    y = windowed_df['avg_fare'].values
    
    # Train model
    print("  - Training Linear Regression model for feature window_start = [hour, minute]...")
    model = LinearRegression()
    model.fit(X, y)
    
    print(f"    Model coefficients: {model.coef_}, intercept: {model.intercept_:.2f}")
    
    # Save model
    print(f"  - Saving model to {MODEL_PATH}...")
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"[Model Saved] -> {MODEL_PATH}")
else:
    print(f"[Model Found] Using existing model at {MODEL_PATH}")
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print("  Model loaded successfully")


# --- PART 2: STREAMING INFERENCE ---
print("\n[Inference Phase] Starting real-time trend prediction stream...")

def connect_to_socket(host="localhost", port=9998, max_retries=5):
    """Connect to the data generator socket"""
    for attempt in range(max_retries):
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.connect((host, port))
            print(f"  ✓ Connected to {host}:{port}")
            return sock
        except:
            if attempt < max_retries - 1:
                print(f"  Attempt {attempt + 1}/{max_retries}: Connection failed, retrying...")
            else:
                print(f"  ✗ Failed to connect after {max_retries} attempts")
                sys.exit(1)

# Connect to socket
print("  - Connecting to data stream on localhost:9998...")
sock = connect_to_socket()

# Streaming configuration
WINDOW_SIZE = timedelta(minutes=5)  # 5-minute tumbling window
SLIDE_SIZE = timedelta(minutes=1)   # 1-minute sliding interval  
WATERMARK_DELAY = timedelta(minutes=1)  # 1-minute watermark

# Track windows
windows = {}  # {window_start: {'records': [...], 'emitted': False}}
line_buffer = ""
last_emit_time = None
batch_num = 1

print("\n" +"-"*80)
print("STREAMING TREND PREDICTIONS STARTING...")
print("-"*80 + "\n")

try:
    while True:
        # Receive data from socket
        data = sock.recv(4096).decode('utf-8')
        if not data:
            break
        
        # Add to buffer and process complete lines
        line_buffer += data
        lines = line_buffer.split('\n')
        
        # Process all complete lines
        for line in lines[:-1]:  # All but last (potentially incomplete) line
            if line.strip():
                try:
                    ride_data = json.loads(line)
                    
                    # Parse timestamp
                    ts = datetime.strptime(ride_data['timestamp'], "%Y-%m-%d %H:%M:%S")
                    fare = float(ride_data['fare_amount'])
                    
                    # Add to appropriate windows (5-minute tumbling + 1-minute sliding)
                    base_window = ts.replace(second=0, microsecond=0)
                    base_window = base_window.replace(minute=(base_window.minute // 5) * 5)  # Floor to 5-min boundary
                    
                    # Add to all overlapping windows (sliding window)
                    for window_offset in range(-1, 5):  # Can belong to multiple sliding windows
                        window_start = base_window + timedelta(minutes=window_offset)
                        
                        if window_start not in windows:
                            windows[window_start] = {'records': [], 'emitted': False}
                        
                        windows[window_start]['records'].append(fare)
                
                except (json.JSONDecodeError, ValueError, KeyError):
                    pass  # Skip malformed lines
        
        # Update buffer
        line_buffer = lines[-1]
        
        # Check windows ready to emit (watermark logic)
        current_time = datetime.now()
        windows_to_emit = []
        
        for window_start in sorted(windows.keys()):
            window_end = window_start + WINDOW_SIZE
            
            # Check if watermark has passed (1 minute after window end)
            if not windows[window_start]['emitted'] and current_time >= (window_end + WATERMARK_DELAY):
                windows_to_emit.append(window_start)
        
        # Emit ready windows
        if windows_to_emit:
            print(f"-------------------------------------------")
            print(f"Batch: {batch_num}")
            print(f"-------------------------------------------")
            
            batch_data = []
            for window_start in windows_to_emit:
                records = windows[window_start]['records']
                if records:
                    avg_fare = np.mean(records)
                    window_end = window_start + WINDOW_SIZE
                    
                    # Make prediction using hour and minute features
                    hour = window_start.hour
                    minute = window_start.minute
                    features = np.array([[hour, minute]])
                    predicted_fare = model.predict(features)[0]
                    
                    batch_data.append({
                        'window_start': window_start.strftime("%Y-%m-%d %H:%M:%S"),
                        'window_end': window_end.strftime("%Y-%m-%d %H:%M:%S"),
                        'avg_fare': round(avg_fare, 3),
                        'predicted_next_avg_fare': round(predicted_fare, 3)
                    })
                    
                    windows[window_start]['emitted'] = True
            
            if batch_data:
                df_batch = pd.DataFrame(batch_data)
                print(df_batch.to_string(index=False))
                print()
                batch_num += 1

except KeyboardInterrupt:
    print("\n\n[STREAM INTERRUPTED] Closing connection...")
except Exception as e:
    print(f"\n[ERROR] {e}")
    import traceback
    traceback.print_exc()
finally:
    sock.close()
    print("[Stream closed]")
