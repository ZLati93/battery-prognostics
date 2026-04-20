#!/usr/bin/env python3
"""Test the Battery Prognostics API with sample predictions."""

import requests
import json
import time

def test_api():
    print('='*60)
    print('TESTING BATTERY PROGNOSTICS API')
    print('='*60)

    # Wait for server to be ready
    time.sleep(2)

    # Test 1: Status endpoint
    print('\n1. Testing /status endpoint...')
    try:
        r = requests.get('http://localhost:8000/status', timeout=10)
        print(f'   Status: {r.status_code}')
        if r.status_code == 200:
            response = r.json()
            print(f'   Response: {response}')
        else:
            print(f'   Error: {r.text}')
    except Exception as e:
        print(f'   Error: {e}')

    # Test 2: SOH prediction
    print('\n2. Testing SOH prediction...')
    try:
        # Send BatteryData format: cycle, voltage, temperature, capacity
        battery_data = {
            "cycle": 50.0,      # Mid-life cycle
            "voltage": 3.8,     # Good voltage
            "temperature": 25.0, # Normal temp
            "capacity": 1.8      # Good capacity (BCt proxy)
        }
        payload = {'features': [battery_data]}
        r = requests.post('http://localhost:8000/predict/soh',
                         json=payload,
                         headers={'Content-Type': 'application/json'},
                         timeout=10)
        print(f'   Status: {r.status_code}')
        if r.status_code == 200:
            result = r.json()
            predictions = result.get('predictions', [])
            mean_pred = result.get('mean', 'N/A')
            std_pred = result.get('std', 'N/A')
            print(f'   SOH Prediction: {mean_pred:.2f}% (std: {std_pred:.3f})')
            if len(predictions) > 0:
                print(f'   Sample prediction: {predictions[0]:.2f}%')
        else:
            print(f'   Error: {r.text}')
    except Exception as e:
        print(f'   Error: {e}')

    # Test 3: RUL prediction
    print('\n3. Testing RUL prediction...')
    try:
        # Send BatteryData format
        battery_data = {
            "cycle": 100.0,     # Later cycle
            "voltage": 3.6,     # Slightly degraded voltage
            "temperature": 28.0, # Slightly higher temp
            "capacity": 1.5      # Degraded capacity
        }
        payload = {'features': [battery_data]}
        r = requests.post('http://localhost:8000/predict/rul',
                         json=payload,
                         headers={'Content-Type': 'application/json'},
                         timeout=10)
        print(f'   Status: {r.status_code}')
        if r.status_code == 200:
            result = r.json()
            predictions = result.get('predictions', [])
            mean_pred = result.get('mean', 'N/A')
            std_pred = result.get('std', 'N/A')
            print(f'   RUL Prediction: {mean_pred:.0f} cycles (std: {std_pred:.1f})')
            if len(predictions) > 0:
                print(f'   Sample prediction: {predictions[0]:.0f} cycles')
        else:
            print(f'   Error: {r.text}')
    except Exception as e:
        print(f'   Error: {e}')

    # Test 4: Combined prediction (doesn't exist)
    print('\n4. Combined prediction endpoint not available (404 expected)')

    # Test 5: Multiple predictions to verify variability
    print('\n5. Testing prediction variability...')
    try:
        soh_predictions = []
        rul_predictions = []

        # Test with different battery conditions
        test_batteries = [
            {"cycle": 20.0, "voltage": 3.9, "temperature": 23.0, "capacity": 1.95},  # Very healthy
            {"cycle": 50.0, "voltage": 3.8, "temperature": 25.0, "capacity": 1.8},   # Healthy
            {"cycle": 100.0, "voltage": 3.6, "temperature": 28.0, "capacity": 1.5}, # Degraded
            {"cycle": 150.0, "voltage": 3.4, "temperature": 30.0, "capacity": 1.2}, # Very degraded
            {"cycle": 180.0, "voltage": 3.2, "temperature": 32.0, "capacity": 0.9}, # End of life
        ]

        for i, battery in enumerate(test_batteries):
            payload = {'features': [battery]}

            # SOH prediction
            r_soh = requests.post('http://localhost:8000/predict/soh',
                                 json=payload,
                                 headers={'Content-Type': 'application/json'},
                                 timeout=5)
            if r_soh.status_code == 200:
                soh_result = r_soh.json()
                mean_soh = soh_result.get('mean', 0)
                soh_predictions.append(mean_soh)

            # RUL prediction
            r_rul = requests.post('http://localhost:8000/predict/rul',
                                 json=payload,
                                 headers={'Content-Type': 'application/json'},
                                 timeout=5)
            if r_rul.status_code == 200:
                rul_result = r_rul.json()
                mean_rul = rul_result.get('mean', 0)
                rul_predictions.append(mean_rul)

        if soh_predictions:
            soh_min, soh_max = min(soh_predictions), max(soh_predictions)
            soh_std = sum((x - sum(soh_predictions)/len(soh_predictions))**2 for x in soh_predictions) ** 0.5 / len(soh_predictions)
            print(f'   SOH Range: {soh_min:.1f}% - {soh_max:.1f}% (std: {soh_std:.3f})')
            if soh_std > 1.0:
                print('   ✅ SOH predictions vary significantly!')
            else:
                print('   ❌ SOH predictions are constant!')

        if rul_predictions:
            rul_min, rul_max = min(rul_predictions), max(rul_predictions)
            rul_std = sum((x - sum(rul_predictions)/len(rul_predictions))**2 for x in rul_predictions) ** 0.5 / len(rul_predictions)
            print(f'   RUL Range: {rul_min:.0f} - {rul_max:.0f} cycles (std: {rul_std:.1f})')
            if rul_std > 10:
                print('   ✅ RUL predictions vary significantly!')
            else:
                print('   ❌ RUL predictions are constant!')

    except Exception as e:
        print(f'   Error: {e}')

    print('\n' + '='*60)
    print('API TESTING COMPLETE')
    print('='*60)

if __name__ == '__main__':
    test_api()