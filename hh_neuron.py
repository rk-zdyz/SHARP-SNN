import numpy as np
from collections import deque

class HodgkinHuxleyNeuron:
    """
    Hodgkin-Huxley (HH) Neuron Model.
    The biophysical gold standard, describing ionic conductances using four coupled 
    non-linear differential equations. While computationally heavy, it serves as the 
    'full precision' baseline in SHARP-SNN.
    """
    def __init__(self, neuron_id, approx_config=None):
        self.id = neuron_id
        
        # Constants
        self.C_m = 1.0     # Membrane capacitance (uF/cm^2)
        self.g_Na = 120.0  # Maximum Na conductance (mS/cm^2)
        self.g_K = 36.0    # Maximum K conductance (mS/cm^2)
        self.g_L = 0.3     # Maximum Leak conductance (mS/cm^2)
        self.E_Na = 50.0   # Na reversal potential (mV)
        self.E_K = -77.0   # K reversal potential (mV)
        self.E_L = -54.387 # Leak reversal potential (mV)
        
        # State variables
        self.V = -65.0     # Membrane potential
        self.m = 0.05
        self.h = 0.6
        self.n = 0.32
        
        self.spike_history = deque(maxlen=500)
        self.is_active = True
        self.approx_config = approx_config
        self.threshold = 0.0 # Typically 0mV crossing indicates a spike in HH
        
        self.dt = 0.01 # HH needs a very small time step for stability

    def step(self, I_inj, current_time):
        """Advances the HH neuron by one integration step. Note: I_inj is the external input current."""
        if not self.is_active:
            return 0

        # Alpha and Beta functions for gating variables
        alpha_m = 0.1 * (self.V + 40.0) / (1.0 - np.exp(-(self.V + 40.0) / 10.0)) if self.V != -40.0 else 1.0
        beta_m  = 4.0 * np.exp(-(self.V + 65.0) / 18.0)
        
        alpha_h = 0.07 * np.exp(-(self.V + 65.0) / 20.0)
        beta_h  = 1.0 / (1.0 + np.exp(-(self.V + 35.0) / 10.0))
        
        alpha_n = 0.01 * (self.V + 55.0) / (1.0 - np.exp(-(self.V + 55.0) / 10.0)) if self.V != -55.0 else 0.1
        beta_n  = 0.125 * np.exp(-(self.V + 65.0) / 80.0)

        # Update gating variables
        self.m += self.dt * (alpha_m * (1.0 - self.m) - beta_m * self.m)
        self.h += self.dt * (alpha_h * (1.0 - self.h) - beta_h * self.h)
        self.n += self.dt * (alpha_n * (1.0 - self.n) - beta_n * self.n)

        # Compute ionic currents
        I_Na = self.g_Na * (self.m**3) * self.h * (self.V - self.E_Na)
        I_K  = self.g_K * (self.n**4) * (self.V - self.E_K)
        I_L  = self.g_L * (self.V - self.E_L)

        # Update membrane potential
        dV = (I_inj - I_Na - I_K - I_L) / self.C_m
        old_v = self.V
        self.V += self.dt * dV

        # Approximate Computing: Quantize membrane potential
        if self.approx_config and self.approx_config.potential_levels > 0:
            levels = self.approx_config.potential_levels
            self.V = np.round(self.V * levels) / levels

        # Firing condition (upward crossing of 0 mV)
        if old_v < self.threshold and self.V >= self.threshold:
            self.spike_history.append(current_time)
            return 1
        else:
            return 0

    def get_spike_rate(self, window=100):
        if not self.spike_history:
            return 0.0
        recent_spikes = [t for t in self.spike_history if t >= (self.spike_history[-1] - window)]
        return len(recent_spikes) / window

    def inject_fault(self, fault_type):
        if fault_type == "Silent":
            self.threshold = 9999.0
        elif fault_type == "Hyperactive":
            self.threshold = -65.0 # Fires continuously
        elif fault_type == "Dead":
            self.is_active = False

    def repair(self):
        self.threshold = 0.0
        self.V = -65.0
        self.m, self.h, self.n = 0.05, 0.6, 0.32
        self.is_active = True
