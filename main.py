
import sys
import os
import time
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from orion.simulation.generator import SignalGenerator
from orion.perception.features import StatisticalExtractor
from orion.models.anomaly import IsolationForestDetector

def main():
    print("ORION-MIND System Initializing...")
    print("Mode: ACTIVE OBSERVATION (PHASE 1 - INTELLIGENCE)")
    print("-" * 60)
    
    # Initialize Pipeline Components
    generator = SignalGenerator(window_size=256, random_seed=42)
    extractor = StatisticalExtractor()
    detector = IsolationForestDetector(buffer_size=50) # Small buffer for faster startup in demo
    
    # Simulation Loop
    try:
        step = 0
        while True:
            # 1. Observation (Raw Data)
            raw_obs = generator.next_observation()
            
            # 2. Perception (Feature Extraction)
            feat_obs = extractor.process(raw_obs)
            
            # 3. Decision (Anomaly Detection)
            result = detector.decide(feat_obs)
            
            # Output Log
            timestamp = raw_obs.metadata['timestamp']
            status = result['status']
            score = result['score']
            decision = result['decision']
            
            # Ground Truth Check
            gt_anomaly = raw_obs.metadata.get('anomaly_injected', 'none')
            
            # Console Output
            log_msg = f"[{timestamp:06.2f}s] Status: {status:10s} | Score: {score:6.3f} | Decision: {decision}"
            
            # Highlight interesting events
            if decision == "FLAG" or gt_anomaly != 'none':
                print(log_msg)
                print(f"      >>> GT: {gt_anomaly} | Features: {np.round(feat_obs.data, 2)}")
            elif step % 10 == 0: # Heartbeat every 10 steps to reduce spam
                print(log_msg)

            time.sleep(0.05) # Speed up simulation slightly
            step += 1
            
    except KeyboardInterrupt:
        print("\nSystem Shutdown.")

if __name__ == "__main__":
    main()
