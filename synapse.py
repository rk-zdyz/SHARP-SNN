import numpy as np


class SynapseLayer:
    def __init__(self, n_pre, n_post, learning_rate=0.01, tau=20.0, approx_config=None, approx_metrics=None):
        self.n_pre = n_pre
        self.n_post = n_post
        self.lr = learning_rate
        self.tau = tau  # Time constant for STDP Window
        self.approx_config = approx_config
        self.approx_metrics = approx_metrics
        self.stdp_call_count = 0  # Tracks calls for STDP interval skipping

        # Initialize weights randomly [0.1, 0.5]
        self.weights = np.random.uniform(0.1, 0.5, (n_pre, n_post))

        # Approximate Computing: Apply initial weight quantization if configured
        if self.approx_config and self.approx_config.weight_precision > 0:
            self._quantize_weights()

        # Track last spike times for STDP
        self.pre_spike_times = np.full(n_pre, -np.inf)
        self.post_spike_times = np.full(n_post, -np.inf)
        
        # Tracks for Traces Propagation
        self.pre_traces = np.zeros(n_pre)
        self.post_traces = np.zeros(n_post)
        self.trace_decay = 0.9

    def _quantize_weights(self):
        """Quantize weights to N discrete levels (simulates reduced-precision hardware)."""
        levels = self.approx_config.weight_precision
        self.weights = np.round(self.weights * levels) / levels
        if self.approx_metrics:
            self.approx_metrics.record_quantization()

    def forward(self, pre_spikes):
        '''Computes input to post-neurons: w*x'''
        # Approximate Computing: Stochastic Computing MACs
        if self.approx_config and getattr(self.approx_config, 'use_stochastic_compute', False):
            rand_w = np.random.rand(*self.weights.shape)
            stochastic_weights = (self.weights > rand_w).astype(float)
            result = np.dot(pre_spikes, stochastic_weights)
        else:
            result = np.dot(pre_spikes, self.weights)

        # Approximate Computing: Randomly skip a fraction of synapse outputs
        if self.approx_config and self.approx_config.synapse_skip > 0:
            total = len(result)
            mask = np.random.rand(total) > self.approx_config.synapse_skip
            skipped = total - np.sum(mask)
            result *= mask

            if self.approx_metrics:
                self.approx_metrics.record_synapse_skip(int(skipped), total)
        else:
            if self.approx_metrics:
                self.approx_metrics.record_op(total=len(result), saved=0)

        return result

    def update_stdp(self, pre_spikes, post_spikes, current_time):
        '''Applies Spike-Timing Dependent Plasticity rule'''

        # Approximate Computing: Only run STDP every N-th call
        self.stdp_call_count += 1
        if self.approx_config and self.approx_config.stdp_interval > 1:
            if self.stdp_call_count % self.approx_config.stdp_interval != 0:
                if self.approx_metrics:
                    self.approx_metrics.record_stdp_skip(skipped=True)
                return
        
        if self.approx_metrics:
            self.approx_metrics.record_stdp_skip(skipped=False)

        # Update spike times
        pre_indices = np.where(pre_spikes > 0)[0]
        post_indices = np.where(post_spikes > 0)[0]
        self.pre_spike_times[pre_indices] = current_time
        self.post_spike_times[post_indices] = current_time

        # LTP: Pre spiked BEFORE Post (Causal)
        for post_idx in post_indices:
            dt = current_time - self.pre_spike_times
            valid_mask = (dt > 0) & (dt < 4 * self.tau)
            dw = self.lr * np.exp(-dt[valid_mask] / self.tau)
            self.weights[valid_mask, post_idx] += dw

        # LTD: Post spiked BEFORE Pre (Acausal)
        for pre_idx in pre_indices:
            dt_vals = self.post_spike_times - current_time
            valid_mask = (dt_vals < 0) & (dt_vals > -4 * self.tau)
            dw = -self.lr * np.exp(dt_vals[valid_mask] / self.tau)
            self.weights[pre_idx, valid_mask] += dw

        # Clip weights to prevent explosion
        self.weights = np.clip(self.weights, 0.0, 1.0)

        # Approximate Computing: Quantize weights after update
        if self.approx_config and self.approx_config.weight_precision > 0:
            self._quantize_weights()

    def update_traces_propagation(self, pre_spikes, post_spikes, current_time):
        '''Forward-only learning algorithm (Traces Propagation) using eligibility traces'''
        # Update traces
        self.pre_traces = self.pre_traces * self.trace_decay + pre_spikes
        self.post_traces = self.post_traces * self.trace_decay + post_spikes
        
        # Simplified associative trace learning dw = lr * (pre_trace*post_spike + post_trace*pre_spike)
        # We subtract a baseline or apply a LTD rule to stop runaways
        dw = self.lr * (np.outer(self.pre_traces, post_spikes) - 0.5 * np.outer(self.pre_traces, self.post_traces))
        self.weights += dw
        self.weights = np.clip(self.weights, 0.0, 1.0)
        
        if self.approx_config and self.approx_config.weight_precision > 0:
            self._quantize_weights()
            
    def rewire(self, prune_threshold=0.05, growth_rate=0.05):
        '''Synaptic Rewiring: Prune weak synapses and randomly grow new ones.'''
        # Prune
        weak_mask = self.weights < prune_threshold
        self.weights[weak_mask] = 0.0
        
        # Grow
        total_synapses = self.weights.size
        zero_indices = np.where(self.weights == 0)
        num_zeros = len(zero_indices[0])
        num_grow = int(growth_rate * total_synapses)
        
        if num_zeros > 0 and num_grow > 0:
            grow_indices = np.random.choice(num_zeros, min(num_grow, num_zeros), replace=False)
            r_idx = zero_indices[0][grow_indices]
            c_idx = zero_indices[1][grow_indices]
            # Initialize new random connections slightly above pruning threshold
            self.weights[r_idx, c_idx] = np.random.uniform(0.1, 0.3, len(r_idx))