
from flask import Flask, render_template
from flask_socketio import SocketIO, emit
import numpy as np
import time
import threading
import logging
from network import SharpSNN

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger('SHARP-SNN')

app = Flask(__name__)
app.config['SECRET_KEY'] = 'sharp_snn_secret'
socketio = SocketIO(app, cors_allowed_origins="*")

# Initialize SNN
n_in = 10
n_hidden = 5
n_out = 2
n_backup = 2
snn = SharpSNN(n_in, n_hidden, n_out, n_backup)

simulation_running = False
simulation_speed = 0.1  # seconds per step
snn_lock = threading.Lock()


def simulation_thread():
    global simulation_running
    logger.info("Simulation thread started")
    step = 0
    while True:
        if simulation_running:
            input_data = np.random.rand(n_in) * 1.0

            with snn_lock:
                snn.forward(input_data, time_steps=5, learn=True)
                state = snn.get_state()

            socketio.emit('snn_update', state)
            step += 1

        time.sleep(simulation_speed)


# Start background thread
thread = threading.Thread(target=simulation_thread)
thread.daemon = True
thread.start()


@app.route('/')
def index():
    return render_template('index.html')


@socketio.on('connect')
def handle_connect():
    logger.info('Client connected')
    with snn_lock:
        state = snn.get_state()
    emit('snn_update', state)


@socketio.on('disconnect')
def handle_disconnect():
    logger.info('Client disconnected')


@socketio.on('toggle_simulation')
def handle_toggle(data):
    global simulation_running
    simulation_running = data['running']
    logger.info(f"Simulation {'started' if simulation_running else 'stopped'}")


@socketio.on('inject_fault')
def handle_fault(data):
    neuron_id = data['id']
    fault_type = data['type']
    logger.warning(f"Injecting {fault_type} fault into Neuron {neuron_id}")

    with snn_lock:
        if 0 <= neuron_id < len(snn.neurons):
            snn.neurons[neuron_id].inject_fault(fault_type)
            detected_fault = snn.fault_detector.detect_fault(snn.neurons[neuron_id])
            snn.health_monitor.update_health(neuron_id, detected_fault)
            state = snn.get_state()

    socketio.emit('log_message', {'msg': f"Injected {fault_type} fault into Neuron {neuron_id}"})
    socketio.emit('snn_update', state)


@socketio.on('set_approx_level')
def handle_approx_level(data):
    level = data.get('level', 'full')
    logger.info(f"Setting approximation level to '{level}'")

    with snn_lock:
        try:
            snn.set_approx_level(level)
            state = snn.get_state()
        except ValueError as e:
            socketio.emit('log_message', {'msg': f"Error: {str(e)}"})
            return

    socketio.emit('log_message', {'msg': f"Approximation level set to '{level}'"})
    socketio.emit('snn_update', state)


@socketio.on('reset_network')
def handle_reset():
    global snn
    with snn_lock:
        snn = SharpSNN(n_in, n_hidden, n_out, n_backup)
    logger.info("Network reset")
    socketio.emit('log_message', {'msg': "Network Reset"})


if __name__ == '__main__':
    socketio.run(app, debug=True, port=5000)
