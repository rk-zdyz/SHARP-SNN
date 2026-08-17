import numpy as np


class SpikeEncoder:
    def __init__(self, time_steps=50, method='rate', approx_config=None):
        self.time_steps = time_steps
        self.method = method
        self.approx_config = approx_config
        self.oscillation_period = 10 # For Phase Coding

    def encode(self, data):
        '''Converts continuous data array into spike trains'''
        data = np.clip(data, 0.0, 1.0)

        # Approximate Computing: Add encoding jitter to simulate noisy analog-to-digital conversion
        if self.approx_config and self.approx_config.encoding_jitter > 0:
            jitter = np.random.uniform(
                -self.approx_config.encoding_jitter,
                self.approx_config.encoding_jitter,
                len(data)
            )
            data = np.clip(data + jitter, 0.0, 1.0)

        encoded_spikes = np.zeros((self.time_steps, len(data)))
        
        if self.method == 'rate':
            # Rate encoding value = Probability of spike at each step
            for t in range(self.time_steps):
                rand_vals = np.random.rand(len(data))
                encoded_spikes[t] = (rand_vals < data).astype(float)
                
        elif self.method == 'Temporal':
            # Temporal encoding value = Time of first spike
            spike_times = ((1.0 - data) * (self.time_steps - 1)).astype(int)
            for i, t in enumerate(spike_times):
                encoded_spikes[t, i] = 1.0
                
        elif self.method == 'rank_order':
            # Rank Order Coding: Highest value fires first.
            sorted_indices = np.argsort(data)[::-1] # Descending
            for rank, idx in enumerate(sorted_indices):
                if data[idx] > 0.01: # Only encode non-zeroish values
                    spike_time = min(rank, self.time_steps - 1)
                    encoded_spikes[spike_time, idx] = 1.0
                    
        elif self.method == 'phase':
            # Phase Coding: Spike relative to a background oscillation
            # E.g., time within a period of length T is determined by the data value
            phase_shifts = ((1.0 - data) * (self.oscillation_period - 1)).astype(int)
            for t in range(self.time_steps):
                for i, shift in enumerate(phase_shifts):
                    if data[i] > 0.01 and (t % self.oscillation_period) == shift:
                        encoded_spikes[t, i] = 1.0
                        
        return encoded_spikes

    def decode(self, spike_train):
        '''Estimates original value from spike train (Rate decoding default)'''
        return np.mean(spike_train, axis=0)
