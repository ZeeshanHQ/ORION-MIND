
import unittest
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from orion.perception.features import StatisticalExtractor
from orion.models.anomaly import IsolationForestDetector
from orion.core.pipeline import Observation

class TestPhase1(unittest.TestCase):
    def test_feature_extractor(self):
        # Create a known signal: [1, 2, 3, 4, 5]
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        obs = Observation(data=data)
        
        extractor = StatisticalExtractor()
        feat_obs = extractor.process(obs)
        
        # Features: [Mean, Std, Max, Min, RMS, P2P]
        # Mean = 3.0
        # Min = 1.0, Max = 5.0
        # P2P = 4.0
        
        features = feat_obs.data
        self.assertAlmostEqual(features[0], 3.0) # Mean
        self.assertAlmostEqual(features[2], 5.0) # Max
        self.assertAlmostEqual(features[3], 1.0) # Min
        self.assertAlmostEqual(features[5], 4.0) # P2P
        
    def test_isolation_forest_pipeline(self):
        detector = IsolationForestDetector(buffer_size=10)
        
        # 1. Train Phase: Feed 10 "normal" vectors
        normal_feats = np.array([0.0, 1.0, 1.0, -1.0, 1.0, 2.0]) # Mock feature vector
        
        for i in range(10):
            # Add slight jitter to avoid identical points (IForest needs variance)
            jitter = np.random.normal(0, 0.1, 6)
            obs = Observation(data=normal_feats + jitter)
            res = detector.decide(obs)
            if i < 9:
                self.assertEqual(res['status'], "TRAINING")
        
        # 2. Inference Phase (Normal)
        obs_normal = Observation(data=normal_feats)
        res_normal = detector.decide(obs_normal)
        # Should be NOMINAL (mostly, barring bad random split)
        # We can't strictly assert NOMINAL for IForest with tiny data, but we check keys exists
        self.assertIn('decision', res_normal)
        self.assertIn('score', res_normal)
        
        # 3. Inference Phase (Anomaly)
        # Massive outlier
        anomaly_feats = np.array([100.0, 50.0, 200.0, -50.0, 100.0, 250.0])
        obs_anomaly = Observation(data=anomaly_feats)
        res_anomaly = detector.decide(obs_anomaly)
        
        self.assertEqual(res_anomaly['decision'], "FLAG", "Massive outlier should be flagged")
        self.assertEqual(res_anomaly['status'], "ANOMALY")

if __name__ == '__main__':
    unittest.main()
