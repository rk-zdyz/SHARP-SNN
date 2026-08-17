import numpy as np
from collections import deque

class IzhikevichNeuron:
    """
    Izhikevich (IZH) Neuron Model.
    Provides a low computational overhead way to capture complex spiking behaviors 
    like bursting and chattering.
    
    v' = 0.04v^2 + 5v + 140 - u + I
    u' = a(bv - u)
    if v >= 30mV, then v <- c, u <- u + d
    """
    def __init__(self, neuron_id, a=0.02, b=0.2, c=-65.0, d=8.0, approx_config=None):
        self.id = neuron_id
        
        # Izhikevich parameters (Default: Regular Spiking)
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        
        # State variables
        self.v = self.c # Membrane potential
        self.u = self.b * self.v # Recovery variable
        
        self.spike_history = deque(maxlen=500)
        self.is_active = True
        self.approx_config = approx_config
        self.threshold = 30.0 # Spike threshold for IZH model

        self.dt = 1.0 # Time step in ms

    def step(self, I, current_time):
        if not self.is_active:
            return 0  # Dead neuron

        # Euler method numerical integration
        v_next = self.v + self.dt * (0.04 * (self.v**2) + 5 * self.v + 140 - self.u + I)
        u_next = self.u + self.dt * self.a * (self.b * self.v - self.u)

        self.v = v_next
        self.u = u_next

        # Approximate Computing: Quantize membrane potential
        if self.approx_config and self.approx_config.potential_levels > 0:
            levels = self.approx_config.potential_levels
            self.v = np.round(self.v * levels) / levels

        # Fire: Check if potential exceeds 30mV
        if self.v >= self.threshold:
            self.v = self.c
            self.u = self.u + self.d
            self.spike_history.append(current_time)
            return 1  # Spike
        else:
            return 0  # No spike

    def get_spike_rate(self, window=100):
        if not self.spike_history:
            return 0.0
        recent_spikes = [t for t in self.spike_history if t >= (self.spike_history[-1] - window)]
        return len(recent_spikes) / window

    def inject_fault(self, fault_type):
        if fault_type == "Silent":
            self.threshold = 9999.0
        elif fault_type == "Hyperactive":
            self.threshold = self.c + 1.0
        elif fault_type == "Dead":
            self.is_active = False

    def repair(self):
        self.threshold = 30.0
        self.v = self.c
        self.u = self.b * self.v
        self.is_active = True
