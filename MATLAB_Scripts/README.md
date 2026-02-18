# Multi-Device BLE Central Scheduler - RL Optimization

A complete MATLAB implementation for optimizing Bluetooth Low Energy (BLE) connection scheduling across multiple peripheral devices using Reinforcement Learning.

## 📋 Overview

This project simulates a realistic BLE network where a central device (smartphone) manages multiple peripherals:
- **Buds** (audio streaming, latency-sensitive)
- **Mouse** (HID, latency-sensitive)
- **Keyboard** (HID, lower bandwidth requirements)

The scheduler learns optimal connection interval configurations to balance:
- ✓ Low latency
- ✓ High throughput
- ✓ Power efficiency
- ✓ Packet loss minimization

## 🚀 Quick Start

### Option 1: Standard Q-Learning (Recommended for most users)

```matlab
% Run the main RL scheduler
ble_multidevice_rl_scheduler
```

This will:
1. Train a Q-learning agent for 200 episodes
2. Generate performance visualizations
3. Extract and display the optimal policy
4. Test the learned policy
5. Save results to `ble_rl_scheduler_results.mat`

### Option 2: Deep Q-Network (DQN)

**Requirements:** MATLAB Deep Learning Toolbox

```matlab
% Run the DQN-based scheduler
ble_dqn_scheduler
```

Features:
- Neural network Q-value approximation
- Experience replay buffer
- Target network for stable training
- Better scalability for larger state spaces

### Option 3: Compare All Algorithms

```matlab
% First, run Q-learning and/or DQN
ble_multidevice_rl_scheduler
ble_dqn_scheduler  % Optional

% Then run comparison
ble_comparison_analysis
```

This compares:
1. Random policy (baseline)
2. Greedy policy (always shortest intervals)
3. Fixed optimal (domain knowledge)
4. Q-Learning (if results available)
5. DQN (if results available)

## 📊 Key Features

### 1. State Space (12 states)
- **Interference Level**: Low/High (based on PER)
- **Network Load**: Light/Heavy (< 30% or ≥ 30% airtime)
- **Active Devices**: 1-3 devices currently active

### 2. Action Space (27 actions)
Device-specific connection intervals (ms):
- Buds: [7.5, 10, 15]
- Mouse: [7.5, 10, 15]
- Keyboard: [20, 50, 100]

### 3. Reward Function
Multi-objective optimization:
```matlab
reward = -2.5 × latency + 
         +2.0 × throughput × 10 + 
         -0.8 × (power/100) + 
         -1.2 × packet_loss
```

### 4. RL Configuration
- Learning Rate (α): 0.10
- Discount Factor (γ): 0.90
- Exploration (ε): 0.20 → 0.05 (decay)
- Episodes: 200 (Q-learning) / 500 (DQN)

## 📈 Results & Visualization

All scripts generate comprehensive visualizations:

### Q-Learning Output
- Episode rewards (raw + moving average)
- Average latency over training
- Average throughput trends
- Power consumption
- Packet loss rate
- Q-value heatmap

### Comparison Output
- Side-by-side performance metrics
- Statistical significance tests
- Multi-metric radar chart
- Error bars for confidence intervals

## 📁 File Structure

```
├── ble_multidevice_rl_scheduler.m   # Main Q-learning implementation
├── ble_dqn_scheduler.m               # Deep Q-Network implementation
├── ble_comparison_analysis.m         # Algorithm comparison tool
├── README.md                         # This file
└── Results (generated):
    ├── ble_rl_scheduler_results.mat
    ├── ble_dqn_scheduler_results.mat
    └── ble_comparison_results.mat
```

## 🔬 Technical Details

### Environment Simulation

The BLE environment model includes:

**Latency Calculation:**
```matlab
device_latency = connection_interval + 
                 interference_factor × sensitivity + 
                 load_factor × impact
```

**Throughput Model:**
```matlab
throughput = min(max_rate, base_rate / interval) × 
             (1 - interference_factor)
```

**Power Consumption:**
```matlab
power = base_power + (1000 / interval) × device_multiplier
```

### State Transitions

- Interference: 20% probability of change per step
- Load: 30% probability of change per step
- Active devices: 10% probability of change per step

## 🎯 Expected Performance

After training, you should see:

### Q-Learning (200 episodes)
- Final reward: ~150-200 per episode
- Average latency: ~12-15 ms
- Throughput: ~8-12 Mbps
- Convergence: ~100 episodes

### DQN (500 episodes)
- Final reward: ~180-250 per episode
- Average latency: ~10-13 ms
- Throughput: ~10-14 Mbps
- Convergence: ~200-300 episodes

## 🛠️ Customization

### Modify RL Parameters

```matlab
% In ble_multidevice_rl_scheduler.m
rl_params = struct(...
    'alpha', 0.15, ...        % Increase for faster learning
    'gamma', 0.95, ...        % Increase to prioritize long-term reward
    'epsilon', 0.30, ...      % Increase for more exploration
    'episodes', 300, ...      % More training
    'steps_per_episode', 150  % Longer episodes
);
```

### Add More Devices

```matlab
% Add new device
devices.smartwatch = struct(...
    'type', 'wearable', ...
    'priority', 2, ...
    'latency_sensitive', false ...
);

% Add corresponding action intervals
actions.smartwatch = [15, 30, 100];  % ms
```

### Modify Reward Weights

```matlab
% Prioritize power efficiency over latency
reward = ...
    -1.0 * total_latency + ...      % Reduced from -2.5
    1.5 * total_throughput * 10 + ...
    -2.0 * (total_power / 100) + ... % Increased from -0.5
    -1.0 * packet_loss;
```

## 📊 Understanding the Output

### Optimal Policy Table

```
Interference | Load   | Active | Intervals (ms)      | Q-Value
----------------------------------------------------------------
Low          | Light  | 1      | B:7.5 M:7.5 K:20   | 45.23
Low          | Heavy  | 2      | B:10  M:7.5 K:50   | 38.91
High         | Light  | 3      | B:10  M:10  K:50   | 35.67
...
```

Interpretation:
- **B**: Buds interval
- **M**: Mouse interval  
- **K**: Keyboard interval
- Higher Q-values = better expected performance

### Training Curves

**Good learning indicators:**
1. Rewards trending upward
2. Latency trending downward
3. Throughput stabilizing or increasing
4. Reduced variance over time

**Poor learning indicators:**
1. Flat or decreasing rewards
2. High variance throughout training
3. No clear convergence

## ⚠️ Troubleshooting

### Issue: "Deep Learning Toolbox not available"
**Solution:** The DQN script will automatically fall back to Q-learning. To use DQN, install the Deep Learning Toolbox.

### Issue: Very slow convergence
**Solutions:**
- Increase learning rate (α) to 0.15-0.20
- Reduce epsilon decay to maintain exploration
- Increase episode count

### Issue: High variance in results
**Solutions:**
- Reduce learning rate for stability
- Increase discount factor (γ) for smoother value estimation
- Run more episodes for better convergence

### Issue: Negative final rewards
**Solutions:**
- Check reward function scaling
- Verify environment simulation parameters
- Ensure state transitions are realistic

## 📚 References

### BLE Specifications
- Bluetooth Core Specification v5.4
- Connection interval: 7.5ms - 4000ms
- Typical audio latency target: < 20ms
- HID latency target: < 10ms

### RL Algorithms
- Watkins & Dayan (1992): Q-Learning
- Mnih et al. (2015): Deep Q-Networks
- Sutton & Barto (2018): Reinforcement Learning textbook

## 🤝 Contributing

Potential improvements:
1. Add more realistic channel models
2. Implement prioritized experience replay for DQN
3. Add support for adaptive frequency hopping (AFH)
4. Include quality of service (QoS) constraints
5. Multi-agent scenarios (multiple centrals)

## 📝 License

This is a research/educational implementation. Use freely for academic and commercial purposes.

## 📧 Support

For questions or issues:
1. Check the troubleshooting section above
2. Review the MATLAB output carefully
3. Verify all parameters are within valid ranges
4. Examine the generated plots for insights

---

**Note:** This implementation abstracts the BLE protocol to focus on the scheduling optimization problem. For production deployment, integrate with actual BLE stack APIs and hardware.

**Performance Tip:** Run the Q-learning version first (faster, simpler). Only use DQN if you need to scale to larger state/action spaces or want to experiment with neural network features.
