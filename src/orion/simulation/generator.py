
import numpy as np
from typing import Optional, Dict, Any, Generator
from orion.core.pipeline import Ingestor, Observation

class SignalGenerator(Ingestor):
    """
    Simulates a continuous 1D signal with configurable noise characteristics
    and anomaly injection capabilities.
    """
    def __init__(self, 
                 sample_rate: int = 1000, 
                 window_size: int = 256,
                 noise_type: str = 'white',
                 random_seed: Optional[int] = None):
        self.sample_rate = sample_rate
        self.window_size = window_size
        self.noise_type = noise_type
        self.rng = np.random.default_rng(random_seed)
        self.time_step = 0
        
    def _generate_noise(self, size: int) -> np.ndarray:
        """Generates a noise vector of the specified size."""
        if self.noise_type == 'white':
            return self.rng.normal(0, 1, size)
        elif self.noise_type == 'uniform':
            return self.rng.uniform(-1, 1, size)
        else:
            # Fallback to white noise
            return self.rng.normal(0, 1, size)

    def next_observation(self) -> Observation:
        """
        Generates the next window of data. 
        Simulates a stream by advancing time.
        """
        # Time vector for this window
        start_time = self.time_step / self.sample_rate
        t = np.linspace(start_time, start_time + (self.window_size / self.sample_rate), self.window_size, endpoint=False)
        
        # Base signal: carrier drift (very slow sine wave)
        drift = 0.5 * np.sin(2 * np.pi * 0.05 * t)
        
        # Add noise
        noise = self._generate_noise(self.window_size)
        
        # Combine
        data = drift + noise
        
        # Randomly inject anomaly (simple spike)
        if self.rng.random() < 0.01: # 1% chance per window
            idx = self.rng.integers(0, self.window_size)
            data[idx] += 5.0 # 5-sigma spike
            
        metadata = {
            "timestamp": start_time,
            "source": "simulation_engine",
            "sample_rate": self.sample_rate,
            "anomaly_injected": "spike" if np.max(np.abs(data - drift)) > 4.0 else "none" # simplified ground truth
        }
        
        self.time_step += self.window_size
        return Observation(data=data, metadata=metadata)
