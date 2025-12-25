
import numpy as np
from orion.core.pipeline import Processor, Observation

class StatisticalExtractor(Processor):
    """
    Extracts basic statistical features from a time-series observation.
    Reduces a raw window (e.g., 256 samples) to a low-dimensional feature vector.
    """
    def process(self, observation: Observation) -> Observation:
        raw_data = observation.data
        
        # Calculate features
        features = np.array([
            np.mean(raw_data),
            np.std(raw_data),
            np.max(raw_data),
            np.min(raw_data),
            np.sqrt(np.mean(raw_data**2)), # RMS
            np.max(raw_data) - np.min(raw_data) # Peak-to-Peak
        ])
        
        # Enrich metadata
        new_metadata = observation.metadata.copy()
        new_metadata['processed_by'] = "StatisticalExtractor"
        
        # Return new Observation wrapping the feature vector
        return Observation(data=features, metadata=new_metadata)
