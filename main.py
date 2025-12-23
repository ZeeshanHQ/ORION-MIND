
import sys
import os
import time
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from orion.simulation.generator import SignalGenerator

def main():
    print("ORION-MIND System Initializing...")
    print("Mode: ACTIVE OBSERVATION (SIMULATION)")
    print("-" * 50)
    
    # Initialize Engine
    generator = SignalGenerator(window_size=100, random_seed=42)
    
    # Simulation Loop
    try:
        while True:
            # 1. Observation
            obs = generator.next_observation()
            
            # Placeholder for Analysis (Phase 1)
            signal_mean = np.mean(obs.data)
            signal_max = np.max(np.abs(obs.data))
            
            # Simple threshold logic (Phase 0 placeholder)
            status = "NOMINAL"
            if signal_max > 4.0:
                status = "ANOMALY_DETECTED"
            
            # Output Log
            timestamp = obs.metadata['timestamp']
            print(f"[{timestamp:.2f}s] Signal: {signal_mean:+.3f} | Max: {signal_max:.2f} | Status: {status}")
            
            if status == "ANOMALY_DETECTED":
                print(f"   >>> ALERT! Anomaly detected at {timestamp:.2f}s. GT: {obs.metadata.get('anomaly_injected')}")
            
            time.sleep(0.1) # Simulate real-time delay
            
    except KeyboardInterrupt:
        print("\nSystem Shutdown.")

if __name__ == "__main__":
    main()
