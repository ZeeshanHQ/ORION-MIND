
import numpy as np
from sklearn.ensemble import IsolationForest
from typing import Dict, Any, List
from orion.core.pipeline import Decider, Observation

class IsolationForestDetector(Decider):
    """
    Unsupervised anomaly detection using binary trees.
    """
    def __init__(self, buffer_size: int = 100, contamination: float = 0.01):
        self.buffer_size = buffer_size
        self.contamination = contamination
        self.model = IsolationForest(contamination=self.contamination, random_state=42)
        self.training_buffer: List[np.ndarray] = []
        self.is_trained = False
        
    def decide(self, observation: Observation) -> Dict[str, Any]:
        """
        Ingests a FEATURE VECTOR (from StatisticalExtractor).
        Returns anomaly status.
        """
        features = observation.data.reshape(1, -1)
        
        # Cold start: Collect data for initial training
        if len(self.training_buffer) < self.buffer_size:
            self.training_buffer.append(observation.data)
            return {
                "decision": "IGNORE",
                "status": "TRAINING",
                "confidence": 0.0,
                "score": 0.0
            }
            
        # Initial Training (Once buffer is full)
        if not self.is_trained:
            print(f" [System] Training Isolation Forest on {len(self.training_buffer)} samples...")
            X_train = np.array(self.training_buffer)
            self.model.fit(X_train)
            self.is_trained = True
            
        # Inference
        # score_samples returns negative score for anomalies.
        # predict returns -1 for anomaly, 1 for normal.
        
        score = self.model.score_samples(features)[0] # Lower is more anomalous
        prediction = self.model.predict(features)[0]
        
        is_anomaly = (prediction == -1)
        
        return {
            "decision": "FLAG" if is_anomaly else "IGNORE",
            "status": "ANOMALY" if is_anomaly else "NOMINAL",
            "confidence": -score, # Invert score for "anomaly confidence" roughly
            "score": score
        }
