import numpy as np
from collections import deque


class LIFNeuron:
    def __init__(self, neuron_id, threshold=1.0, decay=0.9, reset_potential=0.0, approx_config=None):
        self.id = neuron_id
        self.threshold = threshold
        self.decay = decay
        self.reset_potential = reset_potential
        self.potential = 0.0
        self.spike_history = deque(maxlen=500)
        self.is_active = True
        self.approx_config = approx_config

        self.original_threshold = threshold
        
        # Homeostatic Plasticity
        self.target_rate = 0.1 # 10% firing probability
        self.homeostasis_rate = 0.001 # Learning rate for threshold adjustment

    def step(self, weighted_input, current_time):
        if not self.is_active:
            return 0  # Dead neuron

        # Integrate: Decay previous potential and add new input
        self.potential = (self.potential * self.decay) + weighted_input

        # Approximate Computing: Quantize membrane potential to N discrete levels
        if self.approx_config and self.approx_config.potential_levels > 0:
            levels = self.approx_config.potential_levels
            self.potential = np.round(self.potential * levels) / levels

        # Fire: Check if potential exceeds threshold
        spiked = 0
        if self.potential >= self.threshold:
            self.potential = self.reset_potential
            self.spike_history.append(current_time)
            spiked = 1  # Spike

        # Homeostatic Plasticity: Adjust threshold to match target firing rate
        if current_time % 10 == 0: # Update every 10 steps to save compute
            current_rate = self.get_spike_rate(window=100)
            rate_error = current_rate - self.target_rate
            # If firing too much (rate_error > 0), raise threshold. If too little, lower threshold.
            self.threshold += self.homeostasis_rate * rate_error
            # Clip threshold to sensible bounds
            self.threshold = max(0.1, min(self.threshold, 5.0))

        return spiked

    def get_spike_rate(self, window=100):
        if not self.spike_history:
            return 0.0
        recent_spikes = [t for t in self.spike_history if t >= (self.spike_history[-1] - window)]
        return len(recent_spikes) / window

    def inject_fault(self, fault_type):
        if fault_type == "Silent":
            self.threshold = 999.0  # Impossible to fire
        elif fault_type == "Hyperactive":
            self.threshold = 0.01  # Fires on noise
        elif fault_type == "Dead":
            self.is_active = False  # Neuron is dead

    def repair(self):
        self.threshold = self.original_threshold
        self.potential = 0.0
        self.is_active = True