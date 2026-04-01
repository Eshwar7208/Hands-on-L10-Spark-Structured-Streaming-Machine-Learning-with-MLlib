#!/usr/bin/env python
"""
Task 4: Real-Time Fare Prediction using scikit-learn
This version avoids the Windows/Java compatibility issues with Spark
"""
import os
import json
import sys
import socket
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import pickle
from pathlib import Path

# Create models directory if it doesn't exist
Path("models").mkdir(exist_ok=True)

MODEL_PATH = "models/fare_model_sklearn.pkl"
TRAINING_DATA_PATH = "training-dataset.csv"

# --- PART 1: MODEL TRAINING (Offline) ---
print("\n" + "="*60)
print("[Task 4] Real-Time Fare Prediction")
print("="*60)

if not os.path.exists(MODEL_PATH):
    print(f"\n[Training Phase] Training a new model using {TRAINING_DATA_PATH}...")
    
    # Load training data
    print("  - Loading training data...")
    df = pd.read_csv(TRAINING_DATA_PATH)
    print(f"    Loaded {len(df)} rows")
    
    # Convert to numeric
    print("  - Preprocessing data...")
    df['distance_km'] = pd.to_numeric(df['distance_km'], errors='coerce')
    df['fare_amount'] = pd.to_numeric(df['fare_amount'], errors='coerce')
    
    # Remove any NaN values
    df = df.dropna(subset=['distance_km', 'fare_amount'])
    print(f"    After cleaning: {len(df)} rows")
    
    # Prepare features and label
    X = df[['distance_km']].values
    y = df['fare_amount'].values
    
    # Train model
    print("  - Training Linear Regression model...")
    model = LinearRegression()
    model.fit(X, y)
    
    # Evaluate on training data
    y_pred = model.predict(X)
    mae = mean_absolute_error(y, y_pred)
    print(f"    Mean Absolute Error on training data: ${mae:.2f}")
    print(f"    Model coefficients: {model.coef_}, intercept: {model.intercept_:.2f}")
    
    # Save model
    print(f"  - Saving model to {MODEL_PATH}...")
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"[Training Complete] Model saved to -> {MODEL_PATH}")
else:
    print(f"[Model Found] Using existing model from {MODEL_PATH}")
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print("  Model loaded successfully")


# --- PART 2: STREAMING INFERENCE ---
print("\n[Inference Phase] Starting real-time fare prediction stream...")

def connect_to_socket(host="localhost", port=9999, max_retries=5):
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
print("  - Connecting to data stream on localhost:9999...")
sock = connect_to_socket()

# Batch counter
batch_num = 1
line_buffer = ""

print("\n" +"-"*80)
print("STREAMING PREDICTIONS STARTING...")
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
        batch_rows = []
        for line in lines[:-1]:  # All but last (potentially incomplete) line
            if line.strip():
                try:
                    ride_data = json.loads(line)
                    
                    # Extract features
                    distance_km = float(ride_data['distance_km'])
                    fare_actual = float(ride_data['fare_amount'])
                    
                    # Make prediction
                    fare_predicted = model.predict([[distance_km]])[0]
                    deviation = abs(fare_actual - fare_predicted)
                    
                    # Store for batch output
                    batch_rows.append({
                        'trip_id': ride_data['trip_id'],
                        'driver_id': ride_data['driver_id'],
                        'distance_km': distance_km,
                        'fare_amount': fare_actual,
                        'predicted_fare': round(fare_predicted, 2),
                        'deviation': round(deviation, 2)
                    })
                except (json.JSONDecodeError, ValueError, KeyError) as e:
                    pass  # Skip malformed lines
        
        # Update buffer with remaining incomplete line
        line_buffer = lines[-1]
        
        # Output batch when we have multiple records
        if len(batch_rows) > 0:
            print(f"-------------------------------------------")
            print(f"Batch: {batch_num}")
            print(f"-------------------------------------------")
            
            # Print as table
            df_batch = pd.DataFrame(batch_rows)
            print(df_batch.to_string(index=False))
            print()
            
            batch_num += 1

except KeyboardInterrupt:
    print("\n\n[STREAM INTERRUPTED] Closing connection...")
except Exception as e:
    print(f"\[ERROR] {e}")
    import traceback
    traceback.print_exc()
finally:
    sock.close()
    print("[Stream closed]")
