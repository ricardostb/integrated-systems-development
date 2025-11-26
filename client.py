import time
import requests
import argparse
import json
import os
import random
import numpy as np

REQUESTS_FILE = 'requests.json'
MODELS = ['1', '2']
SIGNALS = [1, 2, 3]
ALGORITHMS = ['cgnr', 'cgne']
REQUESTS_SENT = 0


def apply_random_signal_gain(signal_data):
    signal_scale = np.max(np.abs(signal_data))
    if signal_scale < 1e-10:
        print("Warning: Signal is too small, skipping scaling")
        return signal_data
    
    signal_normalized = signal_data / signal_scale * 1000.0
    
    S = len(signal_normalized)
    for l in range(S):
        gamma_l = 100 + (1/20) * (l+1) * np.sqrt(l+1)
        signal_normalized[l] *= gamma_l
    
    gain_factor = random.uniform(0.8, 1.2)
    result = signal_normalized * gain_factor
    
    return result

def send_request(creator, destination, model, signal, algorithm):
    global REQUESTS_SENT
    
    signal_path = f'signals/{model}/{signal}.csv'
    signal_data = np.loadtxt(signal_path, delimiter=',')
    signal_modified = apply_random_signal_gain(signal_data)
    temp_signal_path = f'/tmp/signal_{REQUESTS_SENT}.csv'
    np.savetxt(temp_signal_path, signal_modified, delimiter=',', fmt='%.18e')
    
    files = {
        'signal': (
            f'signal_{REQUESTS_SENT}.csv',
            open(temp_signal_path, 'rb'),
            'text/csv'
        )
    }
    data = {'creator': creator, 'model': model, 'algorithm': algorithm, 'request_id': REQUESTS_SENT}

    if destination == 'py':
        url = 'http://localhost:8000/request'
    elif destination == 'java':
        url = 'http://localhost:7001/request'
    else:
        raise ValueError("Destination must be 'py' or 'java'")

    resp = requests.post(url, files=files, data=data)
    
    try:
        print(resp.json())
    except Exception as e:
        print(f"Failed to parse JSON: {e}")
        print(f"Raw response: {resp.text}")

    os.remove(temp_signal_path)

def load_sequence():
    if not os.path.exists(REQUESTS_FILE):
        return []
    
    try:
        with open(REQUESTS_FILE, 'r') as f:
            return json.load(f)
    except (json.JSONDecodeError, ValueError) as e:
        print(f"Warning: {REQUESTS_FILE} is corrupted or invalid: {e}")
        return []

def generate_random_sequence(n=12):
    seq = []
    for _ in range(n):
        seq.append({
            'model': random.choice(MODELS),
            'signal': random.choice(SIGNALS),
            'algorithm': random.choice(ALGORITHMS)
        })
    return seq

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Send request(s) to specified server')
    parser.add_argument('creator', help='Creator name')
    parser.add_argument('destination', choices=['py', 'java'],
                        help='Destination server (py or java)')
    parser.add_argument('--new', action='store_true',
                        help='Generate a new random request sequence')

    args = parser.parse_args()

    if args.new:
        sequence = generate_random_sequence()
        with open(REQUESTS_FILE, 'w') as f:
            json.dump(sequence, f, indent=2)
    else:
        sequence = load_sequence()
        if not sequence:
            print(f"No valid sequence found in {REQUESTS_FILE}; use --new to create one.")
            exit(1)

    for item in sequence:
        REQUESTS_SENT += 1
        send_request(
            args.creator,
            args.destination,
            item['model'],
            item['signal'],
            item['algorithm']
        )
        time.sleep(random.uniform(0.1, 2.5))