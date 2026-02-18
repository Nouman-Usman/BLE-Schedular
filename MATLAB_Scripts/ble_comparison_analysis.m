%% =========================================================================
%% BLE SCHEDULER PERFORMANCE COMPARISON & ANALYSIS
%% =========================================================================
%% Compare: Random, Greedy, Q-Learning, and DQN approaches
%% =========================================================================

clear; clc; close all;

fprintf('=========================================================\n');
fprintf('  BLE SCHEDULER - ALGORITHM COMPARISON\n');
fprintf('=========================================================\n\n');

%% ========== CONFIGURATION ==========
num_test_episodes = 100;
steps_per_episode = 100;

% Action space
actions = struct(...
    'buds', [7.5, 10, 15], ...
    'mouse', [7.5, 10, 15], ...
    'keyboard', [20, 50, 100] ...
);

%% ========== BASELINE 1: RANDOM POLICY ==========
fprintf('Testing Random Policy...\n');
random_results = test_random_policy(num_test_episodes, steps_per_episode, actions);
fprintf('  ✓ Complete\n\n');

%% ========== BASELINE 2: GREEDY POLICY ==========
fprintf('Testing Greedy Policy (Always shortest intervals)...\n');
greedy_results = test_greedy_policy(num_test_episodes, steps_per_episode, actions);
fprintf('  ✓ Complete\n\n');

%% ========== BASELINE 3: FIXED OPTIMAL ==========
fprintf('Testing Fixed Optimal Policy (Domain knowledge)...\n');
fixed_results = test_fixed_policy(num_test_episodes, steps_per_episode, actions);
fprintf('  ✓ Complete\n\n');

%% ========== Q-LEARNING POLICY ==========
fprintf('Testing Q-Learning Policy...\n');
qlearningFile = fullfile(getenv('HOME'), 'Desktop', 'ble_rl_scheduler_results.mat');
if exist(qlearningFile, 'file')
    load(qlearningFile, 'optimal_policy');
    q_learning_results = test_q_policy(optimal_policy, num_test_episodes, steps_per_episode, actions);
    fprintf('  ✓ Complete\n\n');
else
    fprintf('  ! Q-Learning results not found at: %s\n', qlearningFile);
    fprintf('    Run ble_multidevice_rl_scheduler.m first.\n\n');
    q_learning_results = [];
end

%% ========== DQN POLICY ==========
fprintf('Testing DQN Policy...\n');
dqnFile = fullfile(getenv('HOME'), 'Desktop', 'ble_dqn_scheduler_results.mat');
if exist(dqnFile, 'file')
    load(dqnFile, 'net_main', 'action_map');
    dqn_results = test_dqn_policy(net_main, action_map, num_test_episodes, steps_per_episode);
    fprintf('  ✓ Complete\n\n');
else
    fprintf('  ! DQN results not found at: %s\n', dqnFile);
    fprintf('    Run ble_dqn_scheduler.m first.\n\n');
    dqn_results = [];
end

%% ========== COMPARATIVE ANALYSIS ==========
fprintf('=========================================================\n');
fprintf('  PERFORMANCE COMPARISON RESULTS\n');
fprintf('=========================================================\n\n');

fprintf('%-20s | %-10s | %-10s | %-12s | %-10s | %-10s\n', ...
    'Algorithm', 'Reward', 'Latency', 'Throughput', 'Power', 'Loss Rate');
fprintf('%s\n', repmat('-', 1, 90));

% Display results
display_results('Random', random_results);
display_results('Greedy', greedy_results);
display_results('Fixed Optimal', fixed_results);
if ~isempty(q_learning_results)
    display_results('Q-Learning', q_learning_results);
end
if ~isempty(dqn_results)
    display_results('DQN', dqn_results);
end

fprintf('\n');

%% ========== VISUALIZATION ==========
all_results = struct();
all_results.Random = random_results;
all_results.Greedy = greedy_results;
all_results.FixedOptimal = fixed_results;
if ~isempty(q_learning_results)
    all_results.QLearning = q_learning_results;
end
if ~isempty(dqn_results)
    all_results.DQN = dqn_results;
end

visualize_comparison(all_results);

%% ========== STATISTICAL ANALYSIS ==========
fprintf('=========================================================\n');
fprintf('  STATISTICAL SIGNIFICANCE ANALYSIS\n');
fprintf('=========================================================\n\n');

if ~isempty(q_learning_results) && ~isempty(dqn_results)
    % Compare Q-Learning vs DQN
    [h, p] = ttest2(q_learning_results.rewards, dqn_results.rewards);
    fprintf('Q-Learning vs DQN (Reward):\n');
    fprintf('  t-test p-value: %.4f %s\n', p, get_significance(h, p));
    
    [h, p] = ttest2(q_learning_results.latencies, dqn_results.latencies);
    fprintf('  Latency p-value: %.4f %s\n', p, get_significance(h, p));
    
    fprintf('\n');
end

% Compare best RL vs baselines
if ~isempty(q_learning_results)
    [h, p] = ttest2(q_learning_results.rewards, random_results.rewards);
    fprintf('Q-Learning vs Random (Reward):\n');
    fprintf('  t-test p-value: %.4e %s\n', p, get_significance(h, p));
    fprintf('\n');
end

%% ========== SAVE COMPARISON ==========
outputDir = fullfile(getenv('HOME'), 'Desktop');
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end
outputFile = fullfile(outputDir, 'ble_comparison_results.mat');
save(outputFile, 'all_results', 'num_test_episodes');
fprintf('✓ Comparison results saved to: %s\n', outputFile);

%% ========== HELPER FUNCTIONS ==========

function results = test_random_policy(num_episodes, steps, actions)
    rewards = zeros(num_episodes, 1);
    latencies = zeros(num_episodes, 1);
    throughputs = zeros(num_episodes, 1);
    powers = zeros(num_episodes, 1);
    losses = zeros(num_episodes, 1);
    
    for ep = 1:num_episodes
        ep_reward = 0;
        ep_metrics = struct('latency', [], 'throughput', [], 'power', [], 'loss', []);
        
        for s = 1:steps
            % Random action
            buds_int = actions.buds(randi(3));
            mouse_int = actions.mouse(randi(3));
            kbd_int = actions.keyboard(randi(3));
            
            [reward, metrics] = simulate_step(buds_int, mouse_int, kbd_int);
            ep_reward = ep_reward + reward;
            ep_metrics.latency = [ep_metrics.latency, metrics.latency];
            ep_metrics.throughput = [ep_metrics.throughput, metrics.throughput];
            ep_metrics.power = [ep_metrics.power, metrics.power];
            ep_metrics.loss = [ep_metrics.loss, metrics.packet_loss];
        end
        
        rewards(ep) = ep_reward;
        latencies(ep) = mean(ep_metrics.latency);
        throughputs(ep) = mean(ep_metrics.throughput);
        powers(ep) = mean(ep_metrics.power);
        losses(ep) = mean(ep_metrics.loss);
    end
    
    results = struct('rewards', rewards, 'latencies', latencies, ...
        'throughputs', throughputs, 'powers', powers, 'losses', losses);
end

function results = test_greedy_policy(num_episodes, steps, actions)
    % Always use shortest intervals
    rewards = zeros(num_episodes, 1);
    latencies = zeros(num_episodes, 1);
    throughputs = zeros(num_episodes, 1);
    powers = zeros(num_episodes, 1);
    losses = zeros(num_episodes, 1);
    
    buds_int = min(actions.buds);
    mouse_int = min(actions.mouse);
    kbd_int = min(actions.keyboard);
    
    for ep = 1:num_episodes
        ep_reward = 0;
        ep_metrics = struct('latency', [], 'throughput', [], 'power', [], 'loss', []);
        
        for s = 1:steps
            [reward, metrics] = simulate_step(buds_int, mouse_int, kbd_int);
            ep_reward = ep_reward + reward;
            ep_metrics.latency = [ep_metrics.latency, metrics.latency];
            ep_metrics.throughput = [ep_metrics.throughput, metrics.throughput];
            ep_metrics.power = [ep_metrics.power, metrics.power];
            ep_metrics.loss = [ep_metrics.loss, metrics.packet_loss];
        end
        
        rewards(ep) = ep_reward;
        latencies(ep) = mean(ep_metrics.latency);
        throughputs(ep) = mean(ep_metrics.throughput);
        powers(ep) = mean(ep_metrics.power);
        losses(ep) = mean(ep_metrics.loss);
    end
    
    results = struct('rewards', rewards, 'latencies', latencies, ...
        'throughputs', throughputs, 'powers', powers, 'losses', losses);
end

function results = test_fixed_policy(num_episodes, steps, actions)
    % Domain knowledge: balanced intervals
    rewards = zeros(num_episodes, 1);
    latencies = zeros(num_episodes, 1);
    throughputs = zeros(num_episodes, 1);
    powers = zeros(num_episodes, 1);
    losses = zeros(num_episodes, 1);
    
    buds_int = 10;    % Medium for audio
    mouse_int = 7.5;  % Shortest for HID
    kbd_int = 50;     % Medium for keyboard
    
    for ep = 1:num_episodes
        ep_reward = 0;
        ep_metrics = struct('latency', [], 'throughput', [], 'power', [], 'loss', []);
        
        for s = 1:steps
            [reward, metrics] = simulate_step(buds_int, mouse_int, kbd_int);
            ep_reward = ep_reward + reward;
            ep_metrics.latency = [ep_metrics.latency, metrics.latency];
            ep_metrics.throughput = [ep_metrics.throughput, metrics.throughput];
            ep_metrics.power = [ep_metrics.power, metrics.power];
            ep_metrics.loss = [ep_metrics.loss, metrics.packet_loss];
        end
        
        rewards(ep) = ep_reward;
        latencies(ep) = mean(ep_metrics.latency);
        throughputs(ep) = mean(ep_metrics.throughput);
        powers(ep) = mean(ep_metrics.power);
        losses(ep) = mean(ep_metrics.loss);
    end
    
    results = struct('rewards', rewards, 'latencies', latencies, ...
        'throughputs', throughputs, 'powers', powers, 'losses', losses);
end

function results = test_q_policy(optimal_policy, num_episodes, steps, actions)
    % Load state structure
    states = struct('interference', [1,2], 'load', [1,2], 'active_devices', [1,2,3]);
    
    rewards = zeros(num_episodes, 1);
    latencies = zeros(num_episodes, 1);
    throughputs = zeros(num_episodes, 1);
    powers = zeros(num_episodes, 1);
    losses = zeros(num_episodes, 1);
    
    for ep = 1:num_episodes
        ep_reward = 0;
        ep_metrics = struct('latency', [], 'throughput', [], 'power', [], 'loss', []);
        
        for s = 1:steps
            % Random state
            state_idx = randi(length(optimal_policy));
            action_idx = optimal_policy(state_idx);
            
            % Decode action
            [b_idx, m_idx, k_idx] = ind2sub([3, 3, 3], action_idx);
            buds_int = actions.buds(b_idx);
            mouse_int = actions.mouse(m_idx);
            kbd_int = actions.keyboard(k_idx);
            
            [reward, metrics] = simulate_step(buds_int, mouse_int, kbd_int);
            ep_reward = ep_reward + reward;
            ep_metrics.latency = [ep_metrics.latency, metrics.latency];
            ep_metrics.throughput = [ep_metrics.throughput, metrics.throughput];
            ep_metrics.power = [ep_metrics.power, metrics.power];
            ep_metrics.loss = [ep_metrics.loss, metrics.packet_loss];
        end
        
        rewards(ep) = ep_reward;
        latencies(ep) = mean(ep_metrics.latency);
        throughputs(ep) = mean(ep_metrics.throughput);
        powers(ep) = mean(ep_metrics.power);
        losses(ep) = mean(ep_metrics.loss);
    end
    
    results = struct('rewards', rewards, 'latencies', latencies, ...
        'throughputs', throughputs, 'powers', powers, 'losses', losses);
end

function results = test_dqn_policy(net, action_map, num_episodes, steps)
    rewards = zeros(num_episodes, 1);
    latencies = zeros(num_episodes, 1);
    throughputs = zeros(num_episodes, 1);
    powers = zeros(num_episodes, 1);
    losses = zeros(num_episodes, 1);
    
    for ep = 1:num_episodes
        ep_reward = 0;
        ep_metrics = struct('latency', [], 'throughput', [], 'power', [], 'loss', []);
        
        for s = 1:steps
            % Random state
            state = [rand(); rand(); randi(3)/3; rand(); rand(); rand()];
            
            % Get action from network
            q_values = predict(net, state');
            [~, action_idx] = max(q_values);
            
            % Decode action
            intervals = action_map(action_idx, :);
            
            [reward, metrics] = simulate_step(intervals(1), intervals(2), intervals(3));
            ep_reward = ep_reward + reward;
            ep_metrics.latency = [ep_metrics.latency, metrics.latency];
            ep_metrics.throughput = [ep_metrics.throughput, metrics.throughput];
            ep_metrics.power = [ep_metrics.power, metrics.power];
            ep_metrics.loss = [ep_metrics.loss, metrics.packet_loss];
        end
        
        rewards(ep) = ep_reward;
        latencies(ep) = mean(ep_metrics.latency);
        throughputs(ep) = mean(ep_metrics.throughput);
        powers(ep) = mean(ep_metrics.power);
        losses(ep) = mean(ep_metrics.loss);
    end
    
    results = struct('rewards', rewards, 'latencies', latencies, ...
        'throughputs', throughputs, 'powers', powers, 'losses', losses);
end

function [reward, metrics] = simulate_step(buds_int, mouse_int, kbd_int)
    % Simplified simulation
    interference = rand();
    load = rand();
    
    % Latency
    buds_latency = buds_int + interference * 8 + load * 5;
    mouse_latency = mouse_int + interference * 5 + load * 3;
    kbd_latency = kbd_int + interference * 3 + load * 2;
    total_latency = buds_latency * 0.5 + mouse_latency * 0.3 + kbd_latency * 0.2;
    
    % Throughput
    buds_throughput = min(1.5, 120 / buds_int) * (1 - interference * 0.5);
    mouse_throughput = min(0.8, 60 / mouse_int) * (1 - interference * 0.5);
    kbd_throughput = min(0.4, 30 / kbd_int) * (1 - interference * 0.5);
    total_throughput = (buds_throughput + mouse_throughput + kbd_throughput) / 3;
    
    % Power
    power = (1000/buds_int)*0.15 + (1000/mouse_int)*0.08 + (1000/kbd_int)*0.05;
    
    % Packet loss
    packet_loss = interference * 12 + load * 6;
    
    % Reward
    reward = -2.5 * total_latency + 2.0 * total_throughput * 10 + ...
             -0.8 * (power / 100) + -1.2 * packet_loss;
    
    metrics = struct('latency', total_latency, 'throughput', total_throughput, ...
        'power', power, 'packet_loss', packet_loss);
end

function display_results(name, results)
    fprintf('%-20s | %10.2f | %10.2f | %12.2f | %10.2f | %10.2f\n', ...
        name, mean(results.rewards), mean(results.latencies), ...
        mean(results.throughputs), mean(results.powers), mean(results.losses));
end

function sig_str = get_significance(h, p)
    if h == 0
        sig_str = '(Not significant)';
    elseif p < 0.001
        sig_str = '(*** Highly significant)';
    elseif p < 0.01
        sig_str = '(** Very significant)';
    elseif p < 0.05
        sig_str = '(* Significant)';
    else
        sig_str = '(Marginal)';
    end
end

function visualize_comparison(all_results)
    figure('Position', [100, 100, 1600, 900]);
    
    algorithms = fieldnames(all_results);
    num_algs = length(algorithms);
    colors = lines(num_algs);
    
    % Extract data
    rewards_mean = zeros(num_algs, 1);
    rewards_std = zeros(num_algs, 1);
    latency_mean = zeros(num_algs, 1);
    latency_std = zeros(num_algs, 1);
    throughput_mean = zeros(num_algs, 1);
    throughput_std = zeros(num_algs, 1);
    power_mean = zeros(num_algs, 1);
    loss_mean = zeros(num_algs, 1);
    
    for i = 1:num_algs
        alg = algorithms{i};
        rewards_mean(i) = mean(all_results.(alg).rewards);
        rewards_std(i) = std(all_results.(alg).rewards);
        latency_mean(i) = mean(all_results.(alg).latencies);
        latency_std(i) = std(all_results.(alg).latencies);
        throughput_mean(i) = mean(all_results.(alg).throughputs);
        throughput_std(i) = std(all_results.(alg).throughputs);
        power_mean(i) = mean(all_results.(alg).powers);
        loss_mean(i) = mean(all_results.(alg).losses);
    end
    
    % Plot 1: Reward Comparison
    subplot(2, 3, 1);
    bar(rewards_mean);
    hold on;
    errorbar(1:num_algs, rewards_mean, rewards_std, 'k.', 'LineWidth', 1.5);
    set(gca, 'XTickLabel', algorithms);
    ylabel('Average Reward');
    title('Cumulative Reward (Higher is Better)');
    grid on;
    xtickangle(45);
    
    % Plot 2: Latency Comparison
    subplot(2, 3, 2);
    bar(latency_mean);
    hold on;
    errorbar(1:num_algs, latency_mean, latency_std, 'k.', 'LineWidth', 1.5);
    set(gca, 'XTickLabel', algorithms);
    ylabel('Latency (ms)');
    title('Average Latency (Lower is Better)');
    grid on;
    xtickangle(45);
    
    % Plot 3: Throughput Comparison
    subplot(2, 3, 3);
    bar(throughput_mean);
    hold on;
    errorbar(1:num_algs, throughput_mean, throughput_std, 'k.', 'LineWidth', 1.5);
    set(gca, 'XTickLabel', algorithms);
    ylabel('Throughput (Mbps)');
    title('Average Throughput (Higher is Better)');
    grid on;
    xtickangle(45);
    
    % Plot 4: Power Consumption
    subplot(2, 3, 4);
    bar(power_mean);
    set(gca, 'XTickLabel', algorithms);
    ylabel('Power (mW)');
    title('Power Consumption (Lower is Better)');
    grid on;
    xtickangle(45);
    
    % Plot 5: Packet Loss
    subplot(2, 3, 5);
    bar(loss_mean);
    set(gca, 'XTickLabel', algorithms);
    ylabel('Packet Loss (%)');
    title('Packet Loss Rate (Lower is Better)');
    grid on;
    xtickangle(45);
    
    % Plot 6: Radar Chart
    subplot(2, 3, 6);
    
    % Normalize metrics for radar chart (0-1 scale)
    norm_rewards = (rewards_mean - min(rewards_mean)) / (max(rewards_mean) - min(rewards_mean) + eps);
    norm_latency = 1 - (latency_mean - min(latency_mean)) / (max(latency_mean) - min(latency_mean) + eps);
    norm_throughput = (throughput_mean - min(throughput_mean)) / (max(throughput_mean) - min(throughput_mean) + eps);
    norm_power = 1 - (power_mean - min(power_mean)) / (max(power_mean) - min(power_mean) + eps);
    norm_loss = 1 - (loss_mean - min(loss_mean)) / (max(loss_mean) - min(loss_mean) + eps);
    
    % Spider/Radar plot
    categories = {'Reward', 'Low Latency', 'Throughput', 'Low Power', 'Low Loss'};
    angles = linspace(0, 2*pi, 6);
    
    hold on;
    for i = 1:num_algs
        values = [norm_rewards(i), norm_latency(i), norm_throughput(i), ...
                  norm_power(i), norm_loss(i), norm_rewards(i)];
        polarplot(angles, values, '-o', 'LineWidth', 2, 'Color', colors(i,:), ...
                  'DisplayName', algorithms{i});
    end
    thetaticks(rad2deg(angles(1:5)));
    thetaticklabels(categories);
    title('Multi-Metric Performance Radar');
    legend('Location', 'best');
    
    sgtitle('Algorithm Performance Comparison', 'FontSize', 16, 'FontWeight', 'bold');
end
