import numpy as np
from collections import deque
from lif_neuron import LIFNeuron

class Nociceptor(LIFNeuron):
    """
    Biological Feedback Loop: Pain Sensor
    Generates high-frequency spike bursts in response to 'damaging' stimuli
    (e.g., extremely high inputs simulating sharp objects/heat).
    This triggers a withdrawal reflex in the downstream network.
    """
    def __init__(self, neuron_id, danger_threshold=5.0, approx_config=None):
        super().__init__(neuron_id, threshold=1.0, approx_config=approx_config)
        self.danger_threshold = danger_threshold
        self.in_pain = False
        self.burst_duration_remaining = 0
        
    def step(self, input_current, current_time):
        if not self.is_active:
            return 0

        # Check for damaging stimuli
        if input_current >= self.danger_threshold:
            self.in_pain = True
            # Trigger a burst of 5 consecutive spikes
            self.burst_duration_remaining = 5
            
        if self.in_pain and self.burst_duration_remaining > 0:
            self.burst_duration_remaining -= 1
            if self.burst_duration_remaining == 0:
                self.in_pain = False
            self.spike_history.append(current_time)
            return 1 # Force spike (burst behavior)
            
        # Normal behavior if not in pain
        return super().step(input_current, current_time)
