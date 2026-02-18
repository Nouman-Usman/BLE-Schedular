# BLE RL Scheduler

A reinforcement learning system for optimizing Bluetooth Low Energy (BLE) connection scheduling across multiple heterogeneous peripheral devices. The system learns to dynamically adjust connection intervals for three device types — Buds (audio), Mouse (HID), and Keyboard — balancing latency, throughput, power consumption, and packet loss.

---

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Prerequisites](#prerequisites)
- [Repository Structure](#repository-structure)
- [Running Locally](#running-locally)
  - [1. MATLAB Simulation (Start Here)](#1-matlab-simulation-start-here)
  - [2. Python Dashboard (Software-Only Demo)](#2-python-dashboard-software-only-demo)
  - [3. ESP32 Hardware Deployment](#3-esp32-hardware-deployment)
  - [4. Post-Experiment Analysis](#4-post-experiment-analysis)
- [Configuration Reference](#configuration-reference)
- [Expected Outputs](#expected-outputs)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Overview

The BLE RL Scheduler project has three independent components that can be used together as a full stack or independently:

| Component | Purpose | Required Software |
|---|---|---|
| **MATLAB Scripts** | Offline RL training and simulation | MATLAB R2021a+ |
| **ESP32 Firmware** | Real hardware BLE scheduling | Arduino IDE 2.x |
| **Python Dashboard** | Real-time visualization and data logging | Python 3.11+ |

**Reinforcement Learning Details**

- **State space**: 12 states — combinations of interference level (Low/High), traffic load (Light/Heavy), and active device count (1/2/3)
- **Action space**: 27 actions — all combinations of interval settings for Buds (7.5/10/15 ms), Mouse (7.5/10/15 ms), and Keyboard (20/50/100 ms)
- **Reward weights**: Latency (−2.5), Throughput (+2.0), Power (−0.8), Packet Loss (−1.2)
- **Algorithm**: Q-Learning (tabular) and Deep Q-Network (DQN)

---

## System Architecture

```
MATLAB (Offline Training)
        |
        v
  Q-table export (q_table.h)
        |
        v
ESP32 Central  <--BLE-->  ESP32 Peripheral
(RL Agent)                (Simulates 3 devices)
        |
        | Serial @ 115200 baud (CSV)
        v
Python Dashboard (ble_dashboard.py)
        |
        v
  CSV results on Desktop
        |
        v
results.py / comprehensive_analysis.py
```

---

## Prerequisites

### MATLAB Component

- MATLAB R2021a or later (base installation)
- Deep Learning Toolbox *(optional — required only for `ble_dqn_scheduler.m`)*

### Python Component

- Python 3.11 or later
- pip

> The project specifies Python 3.14 in its `.python-version` file. Python 3.11+ works for all current dependencies.

### ESP32 Hardware Component

- 2× ESP32 development boards (any ESP32 DevKit variant)
- 2× USB-A to Micro-USB (or USB-C) cables
- Arduino IDE 2.x
- Arduino libraries:
  - **ESP32 board support** by Espressif
  - **ESP32 BLE Arduino** by Neil Kolban

---

## Repository Structure

```
BLE_RL_Scheduler/
├── MATLAB_Scripts/
│   ├── quick_test.m                  # Fast 20-episode test (~30 sec)
│   ├── ble_complete_standalone.m     # Full 250-episode training (~2–3 min)
│   ├── ble_multidevice_rl_scheduler.m # Q-learning with advanced features
│   ├── ble_dqn_scheduler.m           # Deep Q-Network (requires Deep Learning Toolbox)
│   └── ble_comparison_analysis.m     # Multi-algorithm benchmark
│
├── ESP32_Central/
│   ├── ESP32_Central.ino             # Central node firmware (runs RL agent)
│   └── q_table.h                     # Pre-trained Q-table from MATLAB
│
├── ESP32_Peripheral/
│   └── ESP32_Peripheral.ino          # Peripheral firmware (simulates 3 devices)
│
├── Python_Dashboard/
│   ├── ble_dashboard.py              # Main: live dashboard + serial reader
│   ├── main.py                       # Entry point
│   ├── results.py                    # Post-experiment statistical analysis
│   ├── comprehensive_analysis.py     # Advanced analysis with publication outputs
│   ├── requirements.txt              # Python dependencies
│   └── pyproject.toml
│
├── Matlab Simulation Results/        # Pre-generated visualizations
│   ├── Q Value Heat Map.png
│   ├── Training Progress.png
│   └── ...
│
├── HARDWARE_SETUP.md                 # Detailed hardware wiring and upload guide
└── README.md
```

---

## Running Locally

### 1. MATLAB Simulation (Start Here)

This is the recommended starting point. No hardware is required.

**Step 1 — Open MATLAB and navigate to the scripts directory**

```matlab
cd('/path/to/BLE_RL_Scheduler/MATLAB_Scripts')
```

**Step 2 — Choose a script to run**

| Script | Episodes | Runtime | When to Use |
|---|---|---|---|
| `quick_test` | 20 | ~30 sec | Verify the setup works |
| `ble_complete_standalone` | 250 | ~2–3 min | Recommended full run |
| `ble_multidevice_rl_scheduler` | 200 | ~2 min | Q-learning with advanced metrics |
| `ble_dqn_scheduler` | 500 | ~5–10 min | DQN (requires Deep Learning Toolbox) |
| `ble_comparison_analysis` | Multiple | ~10 min | Compare all algorithms |

**Step 3 — Run the script**

```matlab
quick_test
% or
ble_complete_standalone
```

**Step 4 — View results**

Results (`.mat` files and plots) are automatically saved to your `~/Desktop`. The script generates six plots:

- Training progress (reward over episodes)
- Average latency over time
- Average throughput over time
- Power consumption
- Packet loss rate
- Q-value heat map

**Step 5 — Export the Q-table for ESP32 deployment (optional)**

If you want to deploy a newly trained policy to hardware, the `ble_multidevice_rl_scheduler.m` script prints the Q-table in C array format. Copy this output into `ESP32_Central/q_table.h`.

---

### 2. Python Dashboard (Software-Only Demo)

The Python dashboard can be run without any ESP32 hardware by replaying a saved CSV file or connecting to a live ESP32 device. Follow these steps to set it up.

**Step 1 — Navigate to the dashboard directory**

```bash
cd BLE_RL_Scheduler/Python_Dashboard
```

**Step 2 — Create and activate a virtual environment**

```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate          # Windows
```

**Step 3 — Install dependencies**

```bash
pip install -r requirements.txt
```

The `requirements.txt` installs:

```
pyserial>=3.5
matplotlib>=3.5.0
pandas>=1.3.0
numpy>=1.21.0
scipy
seaborn
```

**Step 4 — Run the dashboard**

```bash
python3 ble_dashboard.py
```

On startup the script:

1. Scans available serial ports and lists them
2. Auto-selects the ESP32 port if one is detected, otherwise prompts you to choose
3. Opens a live matplotlib window with six subplots:
   - Average latency — RL vs Baseline
   - Throughput comparison
   - Packet loss rate
   - RL reward and epsilon decay
   - Per-device latency (Buds, Mouse, Keyboard)
   - Summary statistics table
4. Saves a CSV snapshot to `~/Desktop/ble_rl_results_<timestamp>.csv` every 30 seconds

> **No hardware?** If no ESP32 is connected you can still explore the dashboard by running the analysis tools against an existing CSV file (see [Post-Experiment Analysis](#4-post-experiment-analysis)).

**Step 5 — Stop the dashboard**

Press `Ctrl+C` in the terminal or close the matplotlib window. The final CSV is saved automatically.

---

### 3. ESP32 Hardware Deployment

Follow `HARDWARE_SETUP.md` for full wiring diagrams. This section covers firmware upload only.

#### Install Arduino Board Support

1. Open Arduino IDE 2.x
2. Go to **File → Preferences** and add the following URL to *Additional boards manager URLs*:

   ```
   https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
   ```

3. Go to **Tools → Board → Boards Manager**, search for **esp32**, and install the package by **Espressif Systems**
4. Go to **Tools → Manage Libraries**, search for **ESP32 BLE Arduino** by Neil Kolban, and install it

#### Upload Peripheral Firmware (ESP32 #2)

1. Connect ESP32 #2 to your computer via USB
2. Open `ESP32_Peripheral/ESP32_Peripheral.ino` in Arduino IDE
3. Set **Tools → Board** to `ESP32 Dev Module`
4. Set **Tools → Port** to the port for ESP32 #2 (e.g., `/dev/cu.usbserial-0001` on macOS)
5. Click **Upload**
6. Open **Serial Monitor** at 115200 baud — you should see packet generation logs

#### Upload Central Firmware (ESP32 #1)

1. Ensure `q_table.h` is in the same folder as `ESP32_Central.ino`
2. Connect ESP32 #1 to your computer via a second USB port
3. Open `ESP32_Central/ESP32_Central.ino` in Arduino IDE
4. Set **Tools → Board** to `ESP32 Dev Module`
5. Set **Tools → Port** to the port for ESP32 #1 (a different port from ESP32 #2)
6. Click **Upload**

#### Verify the System

After both boards are powered:

- ESP32 #2 (Peripheral) advertises as a BLE server
- ESP32 #1 (Central) scans, connects, and begins the RL scheduling loop
- ESP32 #1 outputs CSV lines to Serial at 115200 baud in the format:

  ```
  CSV,RL,<time_ms>,<buds_lat>,<mouse_lat>,<kbd_lat>,<throughput>,<loss>,<reward>,<epsilon>
  ```

Run the Python dashboard (`python3 ble_dashboard.py`) and select ESP32 #1's serial port to visualize live data.

---

### 4. Post-Experiment Analysis

Once you have a saved CSV file on your Desktop, use the analysis scripts for deeper insights.

**Basic statistical analysis**

```bash
cd BLE_RL_Scheduler/Python_Dashboard
source .venv/bin/activate
python3 results.py
```

`results.py` produces:

- RL vs Baseline performance comparison with statistical tests (t-test, Mann-Whitney U, Levene's)
- Confidence intervals and effect sizes
- LaTeX table output for research papers (`.tex`)
- HTML summary report (`.html`)

**Comprehensive analysis with publication-ready figures**

```bash
python3 comprehensive_analysis.py
```

`comprehensive_analysis.py` produces:

- Violin and box plots per device
- Reward evolution charts
- Device latency distribution plots
- All figures saved as timestamped `.png` files to the current directory

Both scripts auto-detect the most recent `ble_rl_results_*.csv` file on your Desktop, or prompt you to provide a path.

---

## Configuration Reference

### Python Dashboard (`ble_dashboard.py`)

| Parameter | Default | Description |
|---|---|---|
| `BAUD_RATE` | `115200` | Serial baud rate |
| `BUFFER_LEN` | `200` | Rolling window size for plots |
| `SAVE_INTERVAL` | `30` | CSV save frequency (seconds) |

### ESP32 Central (`ESP32_Central.ino`)

| Parameter | Default | Description |
|---|---|---|
| `RL_ALPHA` | `0.05` | Online learning rate |
| `RL_GAMMA` | `0.90` | Discount factor |
| `RL_EPS_START` | `0.08` | Initial exploration rate |
| `RL_EPS_MIN` | `0.02` | Minimum exploration rate |
| `UPDATE_MS` | `500` | RL decision interval (ms) |
| `MODE_DURATION_MS` | `60000` | Duration of each RL/Baseline cycle (ms) |

### MATLAB Training (`ble_complete_standalone.m`)

| Parameter | Default | Description |
|---|---|---|
| `alpha` | `0.10` | Learning rate |
| `gamma` | `0.90` | Discount factor |
| `epsilon` | `0.20` | Initial exploration rate |
| `epsilon_min` | `0.05` | Minimum epsilon |
| `num_episodes` | `250` | Training episodes |

---

## Expected Outputs

| Metric | RL Mode | Baseline | Improvement |
|---|---|---|---|
| Average latency | ~9–11 ms | ~18–22 ms | ~50% reduction |
| Throughput | Higher | Lower | ~20–30% gain |
| Packet loss | Lower | Higher | ~40% reduction |
| Power (relative) | Lower | Higher | ~15% reduction |

*Results vary based on environment conditions, interference simulation, and training duration.*

---

## Troubleshooting

**MATLAB: `Error: Deep Learning Toolbox not found`**
Run `ble_complete_standalone.m` instead of `ble_dqn_scheduler.m`. The standalone version has no toolbox dependencies.

**MATLAB: Figures do not appear**
Run `close all; clear; clc` and try again. Ensure your MATLAB version is R2021a or later.

**Python: `ModuleNotFoundError`**
Confirm you activated the virtual environment (`source .venv/bin/activate`) before running any script.

**Python: `[Errno 16] Resource busy` on serial port**
The port is already open (e.g., by Arduino IDE Serial Monitor). Close the Serial Monitor first, then rerun the dashboard.

**Python: No serial ports detected**
- Confirm the USB cable supports data (not charge-only)
- On macOS, install the CP210x or CH340 USB-UART driver if the port does not appear in `ls /dev/cu.*`
- Try a different USB port or cable

**Arduino IDE: `A fatal error occurred: Failed to connect to ESP32`**
Hold the `BOOT` button on the ESP32 while clicking Upload, release after the upload begins.

**Arduino IDE: Port is greyed out**
Disconnect and reconnect the USB cable. Verify the USB driver is installed for your board's USB-UART chip.

---

## License

MIT License

Copyright (c) 2025

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
