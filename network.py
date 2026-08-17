import numpy as np
import logging
from lif_neuron import LIFNeuron
from synapse import SynapseLayer
from spike_encoder import SpikeEncoder
from fault_detector import FaultDetector, FaultType
from health_monitor import HealthMonitor
from recovery_engine import RecoveryEngine
from approx_config import ApproxConfig
from approx_metrics import ApproxMetrics

logger = logging.getLogger('SHARP-SNN')

class SharpSNN:
    def __init__(self, n_in, n_hidden, n_out, n_backup=2, approx_level="full"):
        self.n_in = n_in
        self.n_hidden = n_hidden
        self.n_out = n_out
        self.n_backup = n_backup

        # Approximate Computing Configuration
        self.approx_config = ApproxConfig(approx_level)
        self.approx_metrics = ApproxMetrics()

        # Hidden layer neurons (+ backups)
        self.neurons = [LIFNeuron(i, approx_config=self.approx_config) for i in range(n_hidden+n_backup)]

        # Initialize Backups as inactive
        for i in range(n_hidden, n_hidden+n_backup):
            self.neurons[i].is_active= False
        self.active_neuron_ids = list(range(n_hidden))

        # Output layer neurons
        self.output_neurons = [LIFNeuron(n_hidden + n_backup + i, threshold=0.8, approx_config=self.approx_config) for i in range(n_out)]

        # Synapses: Input → Hidden, Hidden → Output
        self.input_synapses = SynapseLayer(n_in, n_hidden+n_backup, approx_config=self.approx_config, approx_metrics=self.approx_metrics)
        self.output_synapses = SynapseLayer(n_hidden+n_backup, n_out, approx_config=self.approx_config, approx_metrics=self.approx_metrics)

        # Components
        self.encoder = SpikeEncoder(approx_config=self.approx_config)
        self.fault_detector = FaultDetector()
        self.health_monitor = HealthMonitor(range(n_hidden+n_backup))
        self.recovery_engine = RecoveryEngine(self)
        self.redistribution_counts = {} # Track "scar tissue"
        self.current_energy = 0
        self.last_output_spikes = np.zeros(n_out)
        self.in_healing_mode = False
        self.healing_mode_steps_remaining = 0

    def set_approx_level(self, level):
        """Change approximation level at runtime across all components."""
        self.approx_config.set_level(level)
        self.approx_metrics.reset()
        logger.info(f"Approximation level changed to '{level}'")

    def get_neuron(self, nid):
        return self.neurons[nid]

    def get_available_backup(self):
        # Only check backup neurons (indices from n_hidden onwards)
        for i in range(self.n_hidden, self.n_hidden + self.n_backup):
            n = self.neurons[i]
            if not n.is_active:
                return n
        return None

    def forward(self, input_data, time_steps = 50, learn=True):
        spikes = self.encoder.encode(input_data)
        output_spikes=[]

        for t in range(time_steps):
            # 1. Input -> Hidden
            in_spike=spikes[t]
            hidden_input= self.input_synapses.forward(in_spike)

            current_hidden_spikes = np.zeros(len(self.neurons))

            # 2. Hidden Layer Update
            for nid in self.active_neuron_ids:
                neuron=self.neurons[nid]
                
                # Cyber-Physical Repair: Override normal activity if in healing mode
                if self.in_healing_mode:
                    # Specific high-frequency firing pattern for nanomaterial repair
                    spike = 1.0 if t % 2 == 0 else 0.0
                else:
                    spike=neuron.step(hidden_input[nid],t)
                    
                current_hidden_spikes[nid]=spike
                
                # 3. Fault Monitoring (Only monitor if not in healing override mode)
                if not self.in_healing_mode:
                    self.fault_detector.record_spike(nid,spike)

            # 4. Hidden -> Output
            output_input = self.output_synapses.forward(current_hidden_spikes)
            current_output_spikes = np.zeros(self.n_out)
            for i, neuron in enumerate(self.output_neurons):
                current_output_spikes[i] = neuron.step(output_input[i], t)
            self.last_output_spikes = current_output_spikes

            # 5. Learning (STDP)
            if learn: 
                self.input_synapses.update_stdp(in_spike, current_hidden_spikes, t)
                self.output_synapses.update_stdp(current_hidden_spikes, current_output_spikes, t)

            # 6. Check Health and Heal
            self._check_and_heal() 
            
            output_spikes.append(current_output_spikes)
            
            # Update Energy Metric (Total spikes in this step)
            self.current_energy = np.sum(current_hidden_spikes) + np.sum(current_output_spikes)
            
            if self.in_healing_mode:
                self.healing_mode_steps_remaining -= 1
                if self.healing_mode_steps_remaining <= 0:
                    self.in_healing_mode = False
                    logger.info("Healing mode completed. Resuming normal operations.")
            
        return np.array(output_spikes)

    def trigger_cyber_physical_healing(self, steps=20):
        """Forces the network into a specific firing pattern to simulate nanomaterial repair."""
        logger.info(f"Triggering Cyber-Physical Healing Mode for {steps} steps...")
        self.in_healing_mode = True
        self.healing_mode_steps_remaining = steps

    def _check_and_heal(self):
        for nid in self.active_neuron_ids:

            # 1. Detect
            fault = self.fault_detector.detect_fault(self.neurons[nid])

            # 2. Monitor
            self.health_monitor.update_health(nid, fault)

            # 3. Heal 
            if self.health_monitor.is_healing(nid):
                # Continue healing
                done = self.health_monitor.tick_healing(nid)
                if done:
                    # We need to determine fault type again for the fix
                    fault = self.fault_detector.detect_fault(self.neurons[nid])
                    if not self.neurons[nid].is_active: fault = "Dead" 
                    
                    action = self.recovery_engine.heal_neuron(nid, fault)
                    self.health_monitor.complete_healing(nid, fault)
                    
                    # Log differently based on severity
                    if "Replaced" in action or "Redistributed" in action:
                        logger.warning(f"CRITICAL RECOVERY: {action}")
                    elif "Max tuning reached" in action:
                         pass # Suppressed to avoid log spam
                    else:
                        logger.info(f"Auto-Tuned Neuron {nid}: {action}")
            
            elif self.health_monitor.needs_healing(nid):
                # Only announce critical failures loudly
                if fault == "DEAD" or fault == "Dead":
                    logger.critical(f"FAILURE DETECTED: Neuron {nid} is DEAD. Initiating Recovery...")
                # For maintenance tasks (Silent/Hyperactive), start silently to avoid spam
                self.health_monitor.start_healing(nid)

    def get_state(self):
        """Returns the current state of the network for visualization."""
        neuron_states = []
        for i, neuron in enumerate(self.neurons):
            
            healing_progress = self.health_monitor.healing_progress.get(neuron.id, 0.0)
            is_healing = self.health_monitor.is_healing(neuron.id)
            scar_tissue = self.redistribution_counts.get(neuron.id, 0)

            state = {
                "id": neuron.id,
                "potential": neuron.potential,
                "threshold": neuron.threshold,
                "is_active": neuron.is_active,
                "is_backup": i >= self.n_hidden, # Simple check based on index
                "fault": "Healthy",
                "health": self.health_monitor.health_scores.get(neuron.id, 1.0),
                "healing_progress": healing_progress,
                "is_healing": is_healing,
                "scar_tissue": scar_tissue
            }
            # Check fault status from health monitor
            if not neuron.is_active:
                state["fault"] = "Dead"
            elif is_healing:
                state["fault"] = "Healing..."
            elif self.health_monitor.health_scores.get(neuron.id, 1.0) < 1.0:
                state["fault"] = "Degraded"
            
            neuron_states.append(state)

        # Output neuron states
        output_states = []
        for i, neuron in enumerate(self.output_neurons):
            output_states.append({
                "id": neuron.id,
                "potential": neuron.potential,
                "threshold": neuron.threshold,
                "is_active": neuron.is_active,
                "spike": float(self.last_output_spikes[i])
            })

        # Synapse weights (significant weights only)
        synapses = []
        rows, cols = self.input_synapses.weights.shape
        for r in range(rows):
            for c in range(cols):
                w = self.input_synapses.weights[r, c]
                if w > 0.05:
                    synapses.append({"source": f"in_{r}", "target": c, "weight": w})

        # Network-wide metrics
        active_count = len(self.active_neuron_ids)
        total_hidden = self.n_hidden
        resilience = active_count / total_hidden if total_hidden > 0 else 0
        total_heals = len(self.recovery_engine.log)

        return {
            "neurons": neuron_states,
            "output_neurons": output_states,
            "synapses": synapses,
            "active_ids": self.active_neuron_ids,
            "logs": self.recovery_engine.log[-5:] if self.recovery_engine.log else [],
            "energy": self.current_energy,
            "metrics": {
                "resilience": round(resilience, 2),
                "total_healing_events": total_heals,
                "active_neurons": active_count,
                "total_hidden": total_hidden
            },
            "approx": self.approx_metrics.get_metrics(self.approx_config.level)
        }