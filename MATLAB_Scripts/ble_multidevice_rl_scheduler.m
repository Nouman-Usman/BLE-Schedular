
clear; clc; close all;

%% ========== CONFIGURATION ==========
fprintf('=========================================================\n');
fprintf('  MULTI-DEVICE BLE CENTRAL SCHEDULER - RL OPTIMIZATION\n');
fprintf('=========================================================\n\n');

% Network topology
devices = struct(...
    'buds', struct('type', 'audio', 'priority', 3, 'latency_sensitive', true), ...
    'mouse', struct('type', 'HID', 'priority', 2, 'latency_sensitive', true), ...
    'keyboard', struct('type', 'HID', 'priority', 1, 'latency_sensitive', false) ...
);

fprintf('NETWORK TOPOLOGY:\n');
fprintf('├─ Central: Phone\n');
fprintf('└─ Peripherals (competing for airtime):\n');
fprintf('   ├─ Buds (audio, latency-sensitive)\n');
fprintf('   ├─ Mouse (HID, latency-sensitive)\n');
fprintf('   └─ Keyboard (HID, lower bandwidth)\n\n');

%% ========== RL PARAMETERS ==========
rl_params = struct(...
    'alpha', 0.10, ...        % Learning rate
    'gamma', 0.90, ...        % Discount factor
    'epsilon', 0.20, ...      % Exploration rate
    'epsilon_decay', 0.995, ...
    'epsilon_min', 0.05, ...
    'episodes', 500, ...      % Training episodes
    'steps_per_episode', 100 ...
);

fprintf('RL CONFIGURATION:\n');
fprintf('├─ Learning Rate (α):        %.2f\n', rl_params.alpha);
fprintf('├─ Discount Factor (γ):      %.2f\n', rl_params.gamma);
fprintf('├─ Exploration (ε):          %.2f\n', rl_params.epsilon);
fprintf('├─ Total Episodes:           %d\n', rl_params.episodes);
fprintf('└─ Steps per Episode:        %d\n\n', rl_params.steps_per_episode);

%% ========== STATE AND ACTION SPACES ==========

% States: [Interference Level, Network Load, Active Devices]
% Interference: Low (PER < 10%), High (PER >= 10%)
% Load: Light (< 30% airtime), Heavy (>= 30% airtime)
% Active: 1-3 devices active
states = struct(...
    'interference', [1, 2], ...  % 1=Low, 2=High
    'load', [1, 2], ...          % 1=Light, 2=Heavy
    'active_devices', [1, 2, 3] ...  % Number of active devices
);

num_states = 2 * 2 * 3; % 12 total states

% Actions: Connection interval configurations (ms)
% Each device can have different intervals
actions = struct(...
    'buds', [7.5, 10, 15], ...
    'mouse', [7.5, 10, 15], ...
    'keyboard', [20, 50, 100] ...
);

num_actions = 3 * 3 * 3; % 27 action combinations

fprintf('STATE SPACE: %d states\n', num_states);
fprintf('├─ Interference: [Low, High]\n');
fprintf('├─ Network Load: [Light, Heavy]\n');
fprintf('└─ Active Devices: [1, 2, 3]\n\n');

fprintf('ACTION SPACE: %d actions\n', num_actions);
fprintf('├─ Buds intervals:     [7.5, 10, 15] ms\n');
fprintf('├─ Mouse intervals:    [7.5, 10, 15] ms\n');
fprintf('└─ Keyboard intervals: [20, 50, 100] ms\n\n');

%% ========== INITIALIZE Q-TABLE ==========
Q = zeros(num_states, num_actions);

% Track performance metrics
metrics = struct(...
    'episode_rewards', zeros(rl_params.episodes, 1), ...
    'avg_latency', zeros(rl_params.episodes, 1), ...
    'avg_throughput', zeros(rl_params.episodes, 1), ...
    'avg_power', zeros(rl_params.episodes, 1), ...
    'packet_loss', zeros(rl_params.episodes, 1) ...
);

%% ========== RL TRAINING LOOP ==========
fprintf('Starting Multi-Device RL Training Loop...\n');
fprintf('=========================================================\n\n');

epsilon = rl_params.epsilon;

for episode = 1:rl_params.episodes
    % Initialize episode
    state_idx = randi(num_states);
    episode_reward = 0;
    
    % Metrics for this episode
    latencies = [];
    throughputs = [];
    powers = [];
    losses = [];
    
    for step = 1:rl_params.steps_per_episode
        % Epsilon-greedy action selection
        if rand() < epsilon
            action_idx = randi(num_actions);
        else
            [~, action_idx] = max(Q(state_idx, :));
        end
        
        % Decode state
        state_decoded = decode_state(state_idx, states);
        
        % Decode action to device-specific intervals
        [buds_interval, mouse_interval, kbd_interval] = decode_action(action_idx, actions);
        
        % Simulate environment
        [reward, next_state_idx, step_metrics] = simulate_ble_environment(...
            state_decoded, buds_interval, mouse_interval, kbd_interval, devices);
        
        % Q-learning update
        Q(state_idx, action_idx) = Q(state_idx, action_idx) + ...
            rl_params.alpha * (reward + rl_params.gamma * max(Q(next_state_idx, :)) - Q(state_idx, action_idx));
        
        % Update tracking
        episode_reward = episode_reward + reward;
        latencies = [latencies, step_metrics.latency];
        throughputs = [throughputs, step_metrics.throughput];
        powers = [powers, step_metrics.power];
        losses = [losses, step_metrics.packet_loss];
        
        % Transition to next state
        state_idx = next_state_idx;
    end
    
    % Decay exploration
    epsilon = max(rl_params.epsilon_min, epsilon * rl_params.epsilon_decay);
    
    % Store episode metrics
    metrics.episode_rewards(episode) = episode_reward;
    metrics.avg_latency(episode) = mean(latencies);
    metrics.avg_throughput(episode) = mean(throughputs);
    metrics.avg_power(episode) = mean(powers);
    metrics.packet_loss(episode) = mean(losses);
    
    % Progress reporting
    if mod(episode, 20) == 0
        fprintf('Episode %3d/%d | Reward: %7.2f | Latency: %5.2fms | Throughput: %5.2fMbps | ε: %.3f\n', ...
            episode, rl_params.episodes, episode_reward, ...
            metrics.avg_latency(episode), metrics.avg_throughput(episode), epsilon);
    end
end

fprintf('\n=========================================================\n');
fprintf('Training Complete!\n');
fprintf('=========================================================\n\n');

%% ========== EXTRACT OPTIMAL POLICY ==========
[optimal_policy, policy_table] = extract_optimal_policy(Q, states, actions);

fprintf('OPTIMAL POLICY EXTRACTED:\n\n');
display_policy_table(policy_table);

%% ========== VISUALIZATION ==========
visualize_results(metrics, Q, states, num_states);

%% ========== TEST OPTIMAL POLICY ==========
fprintf('\n=========================================================\n');
fprintf('TESTING OPTIMAL POLICY\n');
fprintf('=========================================================\n\n');

test_results = test_optimal_policy(optimal_policy, states, actions, devices, 50);

fprintf('Test Results (50 episodes):\n');
fprintf('├─ Average Reward:      %.2f\n', mean(test_results.rewards));
fprintf('├─ Average Latency:     %.2f ms\n', mean(test_results.latencies));
fprintf('├─ Average Throughput:  %.2f Mbps\n', mean(test_results.throughputs));
fprintf('├─ Average Power:       %.2f mW\n', mean(test_results.powers));
fprintf('└─ Packet Loss Rate:    %.2f %%\n', mean(test_results.packet_losses));

%% ========== SAVE RESULTS ==========
% Choose a guaranteed writable location
outputDir = fullfile(getenv('HOME'), 'Desktop');
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end
outputFile = fullfile(outputDir, 'ble_rl_scheduler_results.mat');
save(outputFile, ...
    'Q', ...
    'optimal_policy', ...
    'metrics', ...
    'test_results', ...
    'rl_params');
fprintf('\n✓ Results saved to: %s\n', outputFile);

%% ========== HELPER FUNCTIONS ==========

function state_decoded = decode_state(state_idx, states)
    % Convert linear state index to state components
    num_interference = length(states.interference);
    num_load = length(states.load);
    num_active = length(states.active_devices);
    
    [i, l, a] = ind2sub([num_interference, num_load, num_active], state_idx);
    
    state_decoded = struct(...
        'interference', states.interference(i), ...
        'load', states.load(l), ...
        'active_devices', states.active_devices(a) ...
    );
end

function [buds_int, mouse_int, kbd_int] = decode_action(action_idx, actions)
    % Convert linear action index to device-specific intervals
    [b_idx, m_idx, k_idx] = ind2sub([3, 3, 3], action_idx);
    
    buds_int = actions.buds(b_idx);
    mouse_int = actions.mouse(m_idx);
    kbd_int = actions.keyboard(k_idx);
end

function [reward, next_state_idx, metrics] = simulate_ble_environment(...
    state, buds_interval, mouse_interval, kbd_interval, devices)
    
    % Simulate BLE network behavior based on state and actions
    
    % Base metrics
    interference_factor = (state.interference == 2) * 0.5 + 0.1; % 0.1 or 0.6
    load_factor = (state.load == 2) * 0.4 + 0.2; % 0.2 or 0.6
    
    % Calculate per-device metrics
    
    % BUDS (Audio) - latency critical
    buds_latency = buds_interval + interference_factor * 5 + load_factor * 3;
    buds_throughput = min(1.0, 100 / buds_interval) * (1 - interference_factor);
    buds_power = 50 + (1000 / buds_interval) * 0.1;
    
    % MOUSE (HID) - latency critical
    mouse_latency = mouse_interval + interference_factor * 3 + load_factor * 2;
    mouse_throughput = min(0.5, 50 / mouse_interval) * (1 - interference_factor);
    mouse_power = 30 + (1000 / mouse_interval) * 0.05;
    
    % KEYBOARD (HID) - less critical
    kbd_latency = kbd_interval + interference_factor * 2 + load_factor * 1;
    kbd_throughput = min(0.3, 30 / kbd_interval) * (1 - interference_factor);
    kbd_power = 20 + (1000 / kbd_interval) * 0.03;
    
    % Aggregate metrics
    num_active = state.active_devices;
    
    total_latency = (buds_latency * 0.5 + mouse_latency * 0.3 + kbd_latency * 0.2);
    total_throughput = (buds_throughput + mouse_throughput + kbd_throughput) / num_active;
    total_power = (buds_power + mouse_power + kbd_power) * (num_active / 3);
    
    % Packet loss based on interference and interval mismatch
    packet_loss = interference_factor * 10 + (load_factor * 5);
    
    % Penalty for very short intervals (power consumption)
    interval_penalty = 0;
    if buds_interval < 10, interval_penalty = interval_penalty + 5; end
    if mouse_interval < 10, interval_penalty = interval_penalty + 3; end
    
    % Multi-objective reward function
    % Prioritize: low latency > high throughput > low power > low packet loss
    reward = ...
        -2.0 * total_latency + ...           % Latency penalty (most important)
        1.5 * total_throughput * 10 + ...    % Throughput reward
        -0.5 * (total_power / 100) + ...     % Power penalty
        -1.0 * packet_loss + ...             % Packet loss penalty
        -0.3 * interval_penalty;             % Interval penalty
    
    % State transition
    % Interference changes with 20% probability
    next_interference = state.interference;
    if rand() < 0.2
        next_interference = randi(2);
    end
    
    % Load changes with 30% probability
    next_load = state.load;
    if rand() < 0.3
        next_load = randi(2);
    end
    
    % Active devices changes with 10% probability
    next_active = state.active_devices;
    if rand() < 0.1
        next_active = randi(3);
    end
    
    % Encode next state
    states_struct = struct('interference', [1,2], 'load', [1,2], 'active_devices', [1,2,3]);
    next_state_idx = encode_state(next_interference, next_load, next_active);
    
    % Return metrics
    metrics = struct(...
        'latency', total_latency, ...
        'throughput', total_throughput, ...
        'power', total_power, ...
        'packet_loss', packet_loss ...
    );
end

function state_idx = encode_state(interference, load, active_devices)
    % Convert state components to linear index
    state_idx = sub2ind([2, 2, 3], interference, load, active_devices);
end

function [optimal_policy, policy_table] = extract_optimal_policy(Q, states, actions)
    % Extract the optimal action for each state
    num_states = size(Q, 1);
    optimal_policy = zeros(num_states, 1);
    
    policy_table = cell(num_states, 5);
    
    for s = 1:num_states
        [~, best_action] = max(Q(s, :));
        optimal_policy(s) = best_action;
        
        % Decode state
        state = decode_state(s, states);
        
        % Decode action
        [buds_int, mouse_int, kbd_int] = decode_action(best_action, actions);
        
        % Store in table
        interf_str = {'Low', 'High'};
        load_str = {'Light', 'Heavy'};
        
        policy_table{s, 1} = sprintf('%s', interf_str{state.interference});
        policy_table{s, 2} = sprintf('%s', load_str{state.load});
        policy_table{s, 3} = sprintf('%d', state.active_devices);
        policy_table{s, 4} = sprintf('B:%.1f M:%.1f K:%.1f', buds_int, mouse_int, kbd_int);
        policy_table{s, 5} = sprintf('%.2f', max(Q(s, :)));
    end
end

function display_policy_table(policy_table)
    fprintf('%-15s %-10s %-8s %-20s %-10s\n', 'Interference', 'Load', 'Active', 'Intervals (ms)', 'Q-Value');
    fprintf('%s\n', repmat('-', 1, 75));
    
    for i = 1:size(policy_table, 1)
        fprintf('%-15s %-10s %-8s %-20s %-10s\n', ...
            policy_table{i, 1}, policy_table{i, 2}, policy_table{i, 3}, ...
            policy_table{i, 4}, policy_table{i, 5});
    end
    fprintf('\n');
end

function test_results = test_optimal_policy(optimal_policy, states, actions, devices, num_episodes)
    % Test the learned policy
    rewards = zeros(num_episodes, 1);
    latencies = zeros(num_episodes, 1);
    throughputs = zeros(num_episodes, 1);
    powers = zeros(num_episodes, 1);
    packet_losses = zeros(num_episodes, 1);
    
    for ep = 1:num_episodes
        state_idx = randi(length(optimal_policy));
        action_idx = optimal_policy(state_idx);
        
        % Decode
        state = decode_state(state_idx, states);
        [buds_int, mouse_int, kbd_int] = decode_action(action_idx, actions);
        
        % Simulate
        [reward, ~, metrics] = simulate_ble_environment(...
            state, buds_int, mouse_int, kbd_int, devices);
        
        rewards(ep) = reward;
        latencies(ep) = metrics.latency;
        throughputs(ep) = metrics.throughput;
        powers(ep) = metrics.power;
        packet_losses(ep) = metrics.packet_loss;
    end
    
    test_results = struct(...
        'rewards', rewards, ...
        'latencies', latencies, ...
        'throughputs', throughputs, ...
        'powers', powers, ...
        'packet_losses', packet_losses ...
    );
end

function visualize_results(metrics, Q, states, num_states)
    figure('Position', [100, 100, 1400, 900]);
    
    % Subplot 1: Training Rewards
    subplot(2, 3, 1);
    plot(metrics.episode_rewards, 'LineWidth', 1.5);
    hold on;
    plot(movmean(metrics.episode_rewards, 20), 'r-', 'LineWidth', 2);
    xlabel('Episode');
    ylabel('Cumulative Reward');
    title('Training Progress: Episode Rewards');
    legend('Raw', '20-Episode Moving Average');
    grid on;
    
    % Subplot 2: Average Latency
    subplot(2, 3, 2);
    plot(metrics.avg_latency, 'LineWidth', 1.5);
    hold on;
    plot(movmean(metrics.avg_latency, 20), 'r-', 'LineWidth', 2);
    xlabel('Episode');
    ylabel('Latency (ms)');
    title('Average Latency Over Training');
    legend('Raw', '20-Episode Moving Average');
    grid on;
    
    % Subplot 3: Average Throughput
    subplot(2, 3, 3);
    plot(metrics.avg_throughput, 'LineWidth', 1.5);
    hold on;
    plot(movmean(metrics.avg_throughput, 20), 'r-', 'LineWidth', 2);
    xlabel('Episode');
    ylabel('Throughput (Mbps)');
    title('Average Throughput Over Training');
    legend('Raw', '20-Episode Moving Average');
    grid on;
    
    % Subplot 4: Power Consumption
    subplot(2, 3, 4);
    plot(metrics.avg_power, 'LineWidth', 1.5);
    hold on;
    plot(movmean(metrics.avg_power, 20), 'r-', 'LineWidth', 2);
    xlabel('Episode');
    ylabel('Power (mW)');
    title('Average Power Consumption');
    legend('Raw', '20-Episode Moving Average');
    grid on;
    
    % Subplot 5: Packet Loss
    subplot(2, 3, 5);
    plot(metrics.packet_loss, 'LineWidth', 1.5);
    hold on;
    plot(movmean(metrics.packet_loss, 20), 'r-', 'LineWidth', 2);
    xlabel('Episode');
    ylabel('Packet Loss (%)');
    title('Packet Loss Rate');
    legend('Raw', '20-Episode Moving Average');
    grid on;
    
    % Subplot 6: Q-Value Heatmap
    subplot(2, 3, 6);
    imagesc(Q');
    colorbar;
    xlabel('State');
    ylabel('Action');
    title('Q-Value Heatmap (After Training)');
    
    sgtitle('Multi-Device BLE Scheduler - RL Training Results', 'FontSize', 14, 'FontWeight', 'bold');
end
