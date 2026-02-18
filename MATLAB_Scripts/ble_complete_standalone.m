clear; clc; close all;

fprintf('\n');
fprintf('═══════════════════════════════════════════════════════════════\n');
fprintf('  MULTI-DEVICE BLE CENTRAL SCHEDULER - RL OPTIMIZATION\n');
fprintf('═══════════════════════════════════════════════════════════════\n\n');

%% ========== NETWORK TOPOLOGY ==========
fprintf('NETWORK TOPOLOGY:\n');
fprintf('├─ Central Device:  Phone\n');
fprintf('└─ Peripherals:\n');
fprintf('   ├─ Buds      (Audio streaming, latency-sensitive)\n');
fprintf('   ├─ Mouse     (HID, latency-sensitive)\n');
fprintf('   └─ Keyboard  (HID, moderate requirements)\n\n');

%% ========== RL CONFIGURATION ==========
config = struct(...
    'learning_rate', 0.10, ...
    'discount_factor', 0.90, ...
    'epsilon_start', 0.20, ...
    'epsilon_decay', 0.995, ...
    'epsilon_min', 0.05, ...
    'num_episodes', 500, ...
    'steps_per_episode', 100 ...
);

fprintf('RL PARAMETERS:\n');
fprintf('├─ Learning Rate (α):         %.2f\n', config.learning_rate);
fprintf('├─ Discount Factor (γ):       %.2f\n', config.discount_factor);
fprintf('├─ Initial Exploration (ε):   %.2f\n', config.epsilon_start);
fprintf('├─ Training Episodes:         %d\n', config.num_episodes);
fprintf('└─ Steps per Episode:         %d\n\n', config.steps_per_episode);

num_states = 2 * 2 * 3;  % 12 total states

fprintf('STATE SPACE: %d states\n', num_states);
fprintf('├─ Interference:  [Low, High]\n');
fprintf('├─ Network Load:  [Light, Heavy]\n');
fprintf('└─ Active Device: [1, 2, 3]\n\n');

%% ========== ACTION SPACE ==========
% Actions: Connection interval combinations (ms)
actions = struct(...
    'buds', [7.5, 10, 15], ...
    'mouse', [7.5, 10, 15], ...
    'keyboard', [20, 50, 100] ...
);

num_actions = 3 * 3 * 3;  % 27 combinations

fprintf('ACTION SPACE: %d actions\n', num_actions);
fprintf('├─ Buds:      [7.5, 10, 15] ms\n');
fprintf('├─ Mouse:     [7.5, 10, 15] ms\n');
fprintf('└─ Keyboard:  [20, 50, 100] ms\n\n');

%% ========== INITIALIZE Q-TABLE ==========
Q = zeros(num_states, num_actions)

% Performance tracking
performance = struct(...
    'episode_rewards', zeros(config.num_episodes, 1), ...
    'avg_latency', zeros(config.num_episodes, 1), ...
    'avg_throughput', zeros(config.num_episodes, 1), ...
    'avg_power', zeros(config.num_episodes, 1), ...
    'packet_loss', zeros(config.num_episodes, 1), ...
    'epsilon_history', zeros(config.num_episodes, 1) ...
);

%% ========== TRAINING LOOP ==========
fprintf('═══════════════════════════════════════════════════════════════\n');
fprintf('  STARTING TRAINING\n');
fprintf('═══════════════════════════════════════════════════════════════\n\n');

epsilon = config.epsilon_start;
tic;

for episode = 1:config.num_episodes
    % Initialize episode
    state = randi(num_states);
    episode_reward = 0;
    
    % Episode metrics
    latencies = [];
    throughputs = [];
    powers = [];
    losses = [];
    
    % Episode loop
    for step = 1:config.steps_per_episode
        % Epsilon-greedy action selection
        if rand() < epsilon
            action = randi(num_actions);
        else
            [~, action] = max(Q(state, :));
        end
        
        % Decode action to device intervals
        [buds_interval, mouse_interval, kbd_interval] = decode_action(action, actions);
        
        % Simulate environment step
        [next_state, reward, step_metrics] = simulate_ble_environment(...
            state, buds_interval, mouse_interval, kbd_interval);
        
        % Q-Learning update
        best_next_q = max(Q(next_state, :));
        Q(state, action) = Q(state, action) + ...
            config.learning_rate * (reward + config.discount_factor * best_next_q - Q(state, action));
        
        % Track metrics
        episode_reward = episode_reward + reward;
        latencies = [latencies, step_metrics.latency];
        throughputs = [throughputs, step_metrics.throughput];
        powers = [powers, step_metrics.power];
        losses = [losses, step_metrics.packet_loss];
        
        % Transition to next state
        state = next_state;
    end
    
    % Decay exploration
    epsilon = max(config.epsilon_min, epsilon * config.epsilon_decay);
    
    % Store episode performance
    performance.episode_rewards(episode) = episode_reward;
    performance.avg_latency(episode) = mean(latencies);
    performance.avg_throughput(episode) = mean(throughputs);
    performance.avg_power(episode) = mean(powers);
    performance.packet_loss(episode) = mean(losses);
    performance.epsilon_history(episode) = epsilon;
    
    % Progress display
    if mod(episode, 25) == 0 || episode == 1
        fprintf('Episode %3d/%d | Reward: %8.2f | Latency: %6.2f ms | Throughput: %6.2f Mbps | ε: %.4f\n', ...
            episode, config.num_episodes, ...
            episode_reward, ...
            performance.avg_latency(episode), ...
            performance.avg_throughput(episode), ...
            epsilon);
    end
end

training_time = toc;

fprintf('\n═══════════════════════════════════════════════════════════════\n');
fprintf('  TRAINING COMPLETE\n');
fprintf('═══════════════════════════════════════════════════════════════\n');
fprintf('Training Time: %.2f seconds\n\n', training_time);

%% ========== EXTRACT OPTIMAL POLICY ==========
fprintf('Extracting optimal policy...\n\n');
optimal_policy = zeros(num_states, 1);
policy_summary = cell(num_states, 6);

for s = 1:num_states
    [q_val, best_action] = max(Q(s, :));
    optimal_policy(s) = best_action;
    
    % Decode state
    [interf, load, active] = decode_state(s);
    
    % Decode action
    [buds_int, mouse_int, kbd_int] = decode_action(best_action, actions);
    
    % Store in summary table
    interf_labels = {'Low', 'High'};
    load_labels = {'Light', 'Heavy'};
    
    policy_summary{s, 1} = interf_labels{interf};
    policy_summary{s, 2} = load_labels{load};
    policy_summary{s, 3} = active;
    policy_summary{s, 4} = buds_int;
    policy_summary{s, 5} = mouse_int;
    policy_summary{s, 6} = kbd_int;
end

%% ========== DISPLAY OPTIMAL POLICY ==========
fprintf('═══════════════════════════════════════════════════════════════\n');
fprintf('  OPTIMAL POLICY\n');
fprintf('═══════════════════════════════════════════════════════════════\n\n');
fprintf('%-12s  %-8s  %-8s  %-8s  %-8s  %-8s\n', ...
    'Interference', 'Load', 'Active', 'Buds(ms)', 'Mouse(ms)', 'Kbd(ms)');
fprintf('%s\n', repmat('─', 1, 70));

for s = 1:num_states
    fprintf('%-12s  %-8s  %-8d  %-8.1f  %-8.1f  %-8.1f\n', ...
        policy_summary{s, 1}, policy_summary{s, 2}, policy_summary{s, 3}, ...
        policy_summary{s, 4}, policy_summary{s, 5}, policy_summary{s, 6});
end
fprintf('\n');

%% ========== PERFORMANCE SUMMARY ==========
fprintf('═══════════════════════════════════════════════════════════════\n');
fprintf('  FINAL PERFORMANCE (Last 50 Episodes)\n');
fprintf('═══════════════════════════════════════════════════════════════\n');

last_n = 50;
last_episodes = max(1, config.num_episodes - last_n + 1):config.num_episodes;

fprintf('Average Reward:       %8.2f\n', mean(performance.episode_rewards(last_episodes)));
fprintf('Average Latency:      %8.2f ms\n', mean(performance.avg_latency(last_episodes)));
fprintf('Average Throughput:   %8.2f Mbps\n', mean(performance.avg_throughput(last_episodes)));
fprintf('Average Power:        %8.2f mW\n', mean(performance.avg_power(last_episodes)));
fprintf('Packet Loss Rate:     %8.2f %%\n', mean(performance.packet_loss(last_episodes)));
fprintf('\n');

%% ========== VISUALIZATION ==========
fprintf('Generating visualizations...\n');

fig = figure('Position', [50, 50, 1600, 900], 'Name', 'BLE RL Scheduler Results');
fig.Color = 'white';

% Subplot 1: Episode Rewards
subplot(2, 3, 1);
plot(1:config.num_episodes, performance.episode_rewards, 'b-', 'LineWidth', 1);
hold on;
plot(1:config.num_episodes, movmean(performance.episode_rewards, 20), 'r-', 'LineWidth', 2.5);
xlabel('Episode', 'FontSize', 11);
ylabel('Cumulative Reward', 'FontSize', 11);
title('Training Progress: Episode Rewards', 'FontSize', 12, 'FontWeight', 'bold');
legend('Raw', '20-Episode MA', 'Location', 'best');
grid on;
box on;

% Subplot 2: Average Latency
subplot(2, 3, 2);
plot(1:config.num_episodes, performance.avg_latency, 'b-', 'LineWidth', 1);
hold on;
plot(1:config.num_episodes, movmean(performance.avg_latency, 20), 'r-', 'LineWidth', 2.5);
xlabel('Episode', 'FontSize', 11);
ylabel('Latency (ms)', 'FontSize', 11);
title('Average Latency Over Training', 'FontSize', 12, 'FontWeight', 'bold');
legend('Raw', '20-Episode MA', 'Location', 'best');
grid on;
box on;

% Subplot 3: Average Throughput
subplot(2, 3, 3);
plot(1:config.num_episodes, performance.avg_throughput, 'b-', 'LineWidth', 1);
hold on;
plot(1:config.num_episodes, movmean(performance.avg_throughput, 20), 'r-', 'LineWidth', 2.5);
xlabel('Episode', 'FontSize', 11);
ylabel('Throughput (Mbps)', 'FontSize', 11);
title('Average Throughput Over Training', 'FontSize', 12, 'FontWeight', 'bold');
legend('Raw', '20-Episode MA', 'Location', 'best');
grid on;
box on;

% Subplot 4: Power Consumption
subplot(2, 3, 4);
plot(1:config.num_episodes, performance.avg_power, 'b-', 'LineWidth', 1);
hold on;
plot(1:config.num_episodes, movmean(performance.avg_power, 20), 'r-', 'LineWidth', 2.5);
xlabel('Episode', 'FontSize', 11);
ylabel('Power (mW)', 'FontSize', 11);
title('Power Consumption', 'FontSize', 12, 'FontWeight', 'bold');
legend('Raw', '20-Episode MA', 'Location', 'best');
grid on;
box on;

% Subplot 5: Packet Loss
subplot(2, 3, 5);
plot(1:config.num_episodes, performance.packet_loss, 'b-', 'LineWidth', 1);
hold on;
plot(1:config.num_episodes, movmean(performance.packet_loss, 20), 'r-', 'LineWidth', 2.5);
xlabel('Episode', 'FontSize', 11);
ylabel('Packet Loss (%)', 'FontSize', 11);
title('Packet Loss Rate', 'FontSize', 12, 'FontWeight', 'bold');
legend('Raw', '20-Episode MA', 'Location', 'best');
grid on;
box on;

% Subplot 6: Q-Value Heatmap
subplot(2, 3, 6);
imagesc(Q');
colorbar;
colormap('jet');
xlabel('State', 'FontSize', 11);
ylabel('Action', 'FontSize', 11);
title('Q-Value Heatmap (Final)', 'FontSize', 12, 'FontWeight', 'bold');
box on;

% Overall title
sgtitle('Multi-Device BLE Scheduler - RL Training Results', ...
    'FontSize', 16, 'FontWeight', 'bold');

%% ========== SAVE RESULTS ==========
fprintf('Saving results...\n');
results = struct(...
    'Q_table', Q, ...
    'optimal_policy', optimal_policy, ...
    'policy_summary', {policy_summary}, ...
    'performance', performance, ...
    'config', config, ...
    'training_time', training_time ...
);

% Choose a guaranteed writable location
outputDir = fullfile(getenv('HOME'), 'Desktop');
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end
outputFile = fullfile(outputDir, 'ble_rl_complete_results.mat');
save(outputFile, 'results');
fprintf('✓ Results saved to: %s\n\n', outputFile);

fprintf('═══════════════════════════════════════════════════════════════\n');
fprintf('  ALL DONE!\n');
fprintf('═══════════════════════════════════════════════════════════════\n\n');

%% ========== HELPER FUNCTIONS ==========

function [buds_int, mouse_int, kbd_int] = decode_action(action_idx, actions)
    % Convert linear action index to device intervals
    [b_idx, m_idx, k_idx] = ind2sub([3, 3, 3], action_idx);
    buds_int = actions.buds(b_idx);
    mouse_int = actions.mouse(m_idx);
    kbd_int = actions.keyboard(k_idx);
end

function [interference, load, active_devices] = decode_state(state_idx)
    % Convert linear state index to state components
    [interference, load, active_devices] = ind2sub([2, 2, 3], state_idx);
end

function [next_state, reward, metrics] = simulate_ble_environment(...
    state_idx, buds_interval, mouse_interval, kbd_interval)
    
    % Decode current state
    [interference_level, load_level, active_devices] = decode_state(state_idx);
    
    % Map to actual values
    interference = (interference_level == 2) * 0.5 + 0.1;  % 0.1 or 0.6
    load = (load_level == 2) * 0.4 + 0.2;                  % 0.2 or 0.6
    
    %% Calculate Metrics
    
    % LATENCY (ms) - affected by interval, interference, and load
    buds_latency = buds_interval + interference * 8 + load * 5;
    mouse_latency = mouse_interval + interference * 5 + load * 3;
    kbd_latency = kbd_interval + interference * 3 + load * 2;
    
    % Weighted average (buds most important)
    total_latency = 0.5 * buds_latency + 0.3 * mouse_latency + 0.2 * kbd_latency;
    
    % THROUGHPUT (Mbps)
    buds_throughput = min(1.5, 120 / buds_interval) * (1 - interference * 0.5);
    mouse_throughput = min(0.8, 60 / mouse_interval) * (1 - interference * 0.5);
    kbd_throughput = min(0.4, 30 / kbd_interval) * (1 - interference * 0.5);
    
    total_throughput = (buds_throughput + mouse_throughput + kbd_throughput) / active_devices;
    
    % POWER CONSUMPTION (mW) - inversely proportional to interval
    buds_power = 50 + (1000 / buds_interval) * 0.12;
    mouse_power = 30 + (1000 / mouse_interval) * 0.08;
    kbd_power = 20 + (1000 / kbd_interval) * 0.05;
    
    total_power = (buds_power + mouse_power + kbd_power) * (active_devices / 3);
    
    % PACKET LOSS (%)
    packet_loss = interference * 15 + load * 8;
    
    % Penalty for extremely short intervals (battery drain)
    interval_penalty = 0;
    if buds_interval < 10, interval_penalty = interval_penalty + 5; end
    if mouse_interval < 10, interval_penalty = interval_penalty + 3; end
    
    %% REWARD FUNCTION (Multi-objective)
    % Priorities: Low latency > High throughput > Low power > Low packet loss
    reward = ...
        -2.5 * total_latency + ...              % Latency (most critical)
        +2.0 * total_throughput * 10 + ...      % Throughput
        -0.8 * (total_power / 100) + ...        % Power consumption
        -1.2 * packet_loss + ...                % Packet loss
        -0.3 * interval_penalty;                % Interval penalty
    
    %% STATE TRANSITION (stochastic)
    % Interference changes with 20% probability
    next_interference = interference_level;
    if rand() < 0.20
        next_interference = randi(2);
    end
    
    % Load changes with 30% probability
    next_load = load_level;
    if rand() < 0.30
        next_load = randi(2);
    end
    
    % Active devices changes with 10% probability
    next_active = active_devices;
    if rand() < 0.10
        next_active = randi(3);
    end
    
    % Encode next state
    next_state = sub2ind([2, 2, 3], next_interference, next_load, next_active);
    
    % Return metrics
    metrics = struct(...
        'latency', total_latency, ...
        'throughput', total_throughput, ...
        'power', total_power, ...
        'packet_loss', packet_loss ...
    );
end
