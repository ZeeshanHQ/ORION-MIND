from abc import ABC, abstractmethod
import numpy as np
from typing import Any, Dict, Optional

class Observation(ABC):
    """
    Abstract representation of a single unit of data from the environment.
    Could be a time-series window, a spectral frame, or a feature vector.
    """
    def __init__(self, data: np.ndarray, metadata: Optional[Dict[str, Any]] = None):
        self.data = data
        self.metadata = metadata or {}
        self.timestamp = self.metadata.get("timestamp", 0.0)

class Ingestor(ABC):
    """
    Abstract base class for data ingestion.
    Responsible for fetching/generating raw data and normalizing it into Observations.
    """
    @abstractmethod
    def next_observation(self) -> Optional[Observation]:
        """Retrieve the next data frame."""
        pass

class Processor(ABC):
    """
    Abstract base class for signal processing and feature extraction.
    Transforms raw Observations into a cleaner or higher-dimensional representation.
    """
    @abstractmethod
    def process(self, observation: Observation) -> Observation:
        """Apply transforms (e.g., FFT, wavelet, filtering)."""
        pass

class Decider(ABC):
    """
    Abstract base class for making autonomous decisions based on observations.
    """
    @abstractmethod
    def decide(self, observation: Observation) -> Dict[str, Any]:
        """
        Evaluate the data and return a decision.
        Return dict should ideally contain 'action', 'confidence', 'severity'.
        """
        pass
