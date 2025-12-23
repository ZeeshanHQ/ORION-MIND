
import unittest
import numpy as np
import sys
import os

# Add src to path to allow imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from orion.simulation.generator import SignalGenerator

class TestSignalGenerator(unittest.TestCase):
    def test_dimensions(self):
        gen = SignalGenerator(window_size=100)
        obs = gen.next_observation()
        self.assertEqual(len(obs.data), 100, "Output data length matches window size")
        self.assertIsInstance(obs.data, np.ndarray, "Data is a numpy array")
        
    def test_statistical_properties(self):
        # Generate enough data to check mean/std
        gen = SignalGenerator(window_size=1000, random_seed=42)
        obs = gen.next_observation()
        # White noise mean ~0, std ~1. Drift is small initially.
        self.assertTrue(abs(np.mean(obs.data)) < 0.5, "Mean should be close to 0")
        self.assertTrue(0.5 < np.std(obs.data) < 1.5, "Std dev should be close to 1")

    def test_anomaly_metadata(self):
        # Force anomaly? It's random, so we might not see one in a single pass.
        # But we can check that metadata structure exists
        gen = SignalGenerator()
        obs = gen.next_observation()
        self.assertIn("timestamp", obs.metadata)
        self.assertIn("anomaly_injected", obs.metadata)

if __name__ == '__main__':
    unittest.main()
