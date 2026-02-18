clear; clc; close all;

fprintf('=========================================================\n');
fprintf('  ADVANCED BLE SCHEDULER - DEEP Q-NETWORK (DQN)\n');
fprintf('=========================================================\n\n');

config = struct(...
    'state_dim', 6, ...           
    'action_dim', 27, ...         
    'hidden_layers', [128, 64], ...
    'learning_rate', 0.001, ...
    'gamma', 0.95, ...
    'epsilon_start', 1.0, ...
    'epsilon_end', 0.01, ...
    'epsilon_decay', 0.995, ...
    'batch_size', 32, ...
    'memory_size', 10000, ...
    'episodes', 500, ...
    'steps_per_episode', 100, ...
    'target_update_freq', 10 ...  
);

fprintf('DQN CONFIGURATION:\n');
fprintf('├─ State Dimension:      %d\n', config.state_dim);
fprintf('├─ Action Dimension:     %d\n', config.action_dim);
fprintf('├─ Hidden Layers:        [%s]\n', num2str(config.hidden_layers));
fprintf('├─ Learning Rate:        %.4f\n', config.learning_rate);
fprintf('├─ Replay Buffer Size:   %d\n', config.memory_size);
fprintf('└─ Training Episodes:    %d\n\n', config.episodes);

%% ========== INITIALIZE DQN NETWORKS ==========

% Main Q-Network
layers_main = [
    featureInputLayer(config.state_dim, 'Normalization', 'zscore', 'Name', 'state')
    fullyConnectedLayer(config.hidden_layers(1), 'Name', 'fc1')
    reluLayer('Name', 'relu1')
    fullyConnectedLayer(config.hidden_layers(2), 'Name', 'fc2')
    reluLayer('Name', 'relu2')
    fullyConnectedLayer(config.action_dim, 'Name', 'fc_out')
];

% Target Q-Network (same architecture)
layers_target = layers_main;

% Training options
options = trainingOptions('adam', ...
    'MaxEpochs', 1, ...
    'MiniBatchSize', config.batch_size, ...
    'InitialLearnRate', config.learning_rate, ...
    'Verbose', false, ...
    'Plots', 'none');

% Initialize networks
try
    net_main = trainNetwork(rand(config.state_dim, 1)', rand(1, config.action_dim), layers_main, options);
    net_target = trainNetwork(rand(config.state_dim, 1)', rand(1, config.action_dim), layers_target, options);
    fprintf('✓ Neural networks initialized successfully\n\n');
catch
    warning('Deep Learning Toolbox not available. Falling back to tabular Q-learning.');
    fprintf('Note: Install Deep Learning Toolbox for DQN functionality.\n');
    fprintf('Continuing with standard Q-learning...\n\n');
    
    % Fallback to tabular Q-learning
    run_tabular_version();
    return;
end

%% ========== EXPERIENCE REPLAY BUFFER ==========
replay_buffer = struct(...
    'states', zeros(config.memory_size, config.state_dim), ...
    'actions', zeros(config.memory_size, 1), ...
    'rewards', zeros(config.memory_size, 1), ...
    'next_states', zeros(config.memory_size, config.state_dim), ...
    'dones', zeros(config.memory_size, 1), ...
    'count', 0, ...
    'position', 1 ...
);

%% ========== TRAINING METRICS ==========
metrics = struct(...
    'episode_rewards', zeros(config.episodes, 1), ...
    'avg_latency', zeros(config.episodes, 1), ...
    'avg_throughput', zeros(config.episodes, 1), ...
    'epsilon_history', zeros(config.episodes, 1), ...
    'loss_history', [] ...
);

%% ========== ACTION DECODING MAP ==========
action_map = create_action_map();

%% ========== TRAINING LOOP ==========
fprintf('Starting DQN Training...\n');
fprintf('=========================================================\n\n');

epsilon = config.epsilon_start;

for episode = 1:config.episodes
    % Initialize episode
    state = initialize_state();
    episode_reward = 0;
    episode_latencies = [];
    episode_throughputs = [];
    
    for step = 1:config.steps_per_episode
        % Epsilon-greedy action selection
        if rand() < epsilon
            action = randi(config.action_dim);
        else
            % Forward pass through Q-network
            q_values = predict(net_main, state');
            [~, action] = max(q_values);
        end
        
        % Execute action in environment
        [next_state, reward, done, step_metrics] = step_environment(state, action, action_map);
        
        % Store transition in replay buffer
        replay_buffer = store_transition(replay_buffer, state, action, reward, next_state, done, config);
        
        % Train network if enough samples
        if replay_buffer.count >= config.batch_size
            [net_main, batch_loss] = train_dqn(net_main, net_target, replay_buffer, config);
            metrics.loss_history = [metrics.loss_history; batch_loss];
        end
        
        % Update metrics
        episode_reward = episode_reward + reward;
        episode_latencies = [episode_latencies, step_metrics.latency];
        episode_throughputs = [episode_throughputs, step_metrics.throughput];
        
        % Update state
        state = next_state;
        
        if done
            break;
        end
    end
    
    % Decay epsilon
    epsilon = max(config.epsilon_end, epsilon * config.epsilon_decay);
    
    % Update target network periodically
    if mod(episode, config.target_update_freq) == 0
        net_target = net_main;
    end
    
    % Store episode metrics
    metrics.episode_rewards(episode) = episode_reward;
    metrics.avg_latency(episode) = mean(episode_latencies);
    metrics.avg_throughput(episode) = mean(episode_throughputs);
    metrics.epsilon_history(episode) = epsilon;
    
    % Progress reporting
    if mod(episode, 50) == 0
        fprintf('Episode %3d/%d | Reward: %7.2f | Latency: %5.2fms | Throughput: %5.2fMbps | ε: %.3f\n', ...
            episode, config.episodes, episode_reward, ...
            metrics.avg_latency(episode), metrics.avg_throughput(episode), epsilon);
    end
end

fprintf('\n=========================================================\n');
fprintf('DQN Training Complete!\n');
fprintf('=========================================================\n\n');

%% ========== VISUALIZATION ==========
visualize_dqn_results(metrics, config);

%% ========== SAVE RESULTS ==========
outputDir = fullfile(getenv('HOME'), 'Desktop');
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end
outputFile = fullfile(outputDir, 'ble_dqn_scheduler_results.mat');
save(outputFile, 'net_main', 'metrics', 'config', 'action_map');
fprintf('✓ Results saved to: %s\n', outputFile);

%% ========== HELPER FUNCTIONS ==========

function action_map = create_action_map()
    % Create mapping from action index to device intervals
    buds_intervals = [7.5, 10, 15];
    mouse_intervals = [7.5, 10, 15];
    kbd_intervals = [20, 50, 100];
    
    action_map = zeros(27, 3); % 27 actions × 3 devices
    idx = 1;
    
    for b = 1:3
        for m = 1:3
            for k = 1:3
                action_map(idx, :) = [buds_intervals(b), mouse_intervals(m), kbd_intervals(k)];
                idx = idx + 1;
            end
        end
    end
end

function state = initialize_state()
    % Initialize random state
    % [interference(0-1), load(0-1), active(1-3 normalized), buffer_buds, buffer_mouse, buffer_kbd]
    state = [
        rand();           % interference level
        rand();           % network load
        randi(3) / 3;     % active devices (normalized)
        rand();           % buds buffer fullness
        rand();           % mouse buffer fullness
        rand()            % keyboard buffer fullness
    ];
end

function [next_state, reward, done, metrics] = step_environment(state, action, action_map)
    % Simulate one step in the BLE environment
    
    % Decode action
    intervals = action_map(action, :);
    buds_int = intervals(1);
    mouse_int = intervals(2);
    kbd_int = intervals(3);
    
    % Extract current state
    interference = state(1);
    load = state(2);
    active_devices = round(state(3) * 3);
    
    % Calculate metrics
    buds_latency = buds_int + interference * 8 + load * 5;
    mouse_latency = mouse_int + interference * 5 + load * 3;
    kbd_latency = kbd_int + interference * 3 + load * 2;
    
    total_latency = buds_latency * 0.5 + mouse_latency * 0.3 + kbd_latency * 0.2;
    
    buds_throughput = min(1.5, 120 / buds_int) * (1 - interference * 0.5);
    mouse_throughput = min(0.8, 60 / mouse_int) * (1 - interference * 0.5);
    kbd_throughput = min(0.4, 30 / kbd_int) * (1 - interference * 0.5);
    
    total_throughput = (buds_throughput + mouse_throughput + kbd_throughput) / max(1, active_devices);
    
    % Power consumption
    power = (1000/buds_int)*0.15 + (1000/mouse_int)*0.08 + (1000/kbd_int)*0.05;
    
    % Packet loss
    packet_loss = interference * 12 + load * 6;
    
    % Reward calculation
    reward = ...
        -2.5 * total_latency + ...
        2.0 * total_throughput * 10 + ...
        -0.8 * (power / 100) + ...
        -1.2 * packet_loss;
    
    % State transition
    next_interference = min(1, max(0, interference + randn()*0.1));
    next_load = min(1, max(0, load + randn()*0.1));
    next_active = min(1, max(0.33, (active_devices/3) + (rand()-0.5)*0.2));
    
    % Buffer dynamics (simplified)
    next_buds_buffer = min(1, max(0, state(4) + (rand()-0.5)*0.2));
    next_mouse_buffer = min(1, max(0, state(5) + (rand()-0.5)*0.15));
    next_kbd_buffer = min(1, max(0, state(6) + (rand()-0.5)*0.1));
    
    next_state = [next_interference; next_load; next_active; ...
                  next_buds_buffer; next_mouse_buffer; next_kbd_buffer];
    
    % Episode termination
    done = (rand() < 0.01); % 1% chance of random termination
    
    % Metrics
    metrics = struct(...
        'latency', total_latency, ...
        'throughput', total_throughput, ...
        'power', power, ...
        'packet_loss', packet_loss ...
    );
end

function replay_buffer = store_transition(buffer, state, action, reward, next_state, done, config)
    % Store transition in circular buffer
    pos = buffer.position;
    
    buffer.states(pos, :) = state';
    buffer.actions(pos) = action;
    buffer.rewards(pos) = reward;
    buffer.next_states(pos, :) = next_state';
    buffer.dones(pos) = done;
    
    buffer.count = min(buffer.count + 1, config.memory_size);
    buffer.position = mod(pos, config.memory_size) + 1;
    
    replay_buffer = buffer;
end

function [net, loss] = train_dqn(net_main, net_target, buffer, config)
    % Sample mini-batch from replay buffer
    if buffer.count < config.batch_size
        loss = 0;
        net = net_main;
        return;
    end
    
    indices = randperm(buffer.count, config.batch_size);
    
    states = buffer.states(indices, :);
    actions = buffer.actions(indices);
    rewards = buffer.rewards(indices);
    next_states = buffer.next_states(indices, :);
    dones = buffer.dones(indices);
    
    % Compute target Q-values using target network
    next_q_values = predict(net_target, next_states);
    max_next_q = max(next_q_values, [], 2);
    targets = rewards + config.gamma * max_next_q .* (1 - dones);
    
    % Current Q-values
    current_q_values = predict(net_main, states);
    
    % Create training targets
    y_train = current_q_values;
    for i = 1:config.batch_size
        y_train(i, actions(i)) = targets(i);
    end
    
    % Train network
    options = trainingOptions('adam', ...
        'MaxEpochs', 1, ...
        'MiniBatchSize', config.batch_size, ...
        'InitialLearnRate', config.learning_rate, ...
        'Verbose', false, ...
        'Plots', 'none');
    
    net = trainNetwork(states, y_train, net_main.Layers, options);
    
    % Calculate loss (MSE)
    loss = mean((current_q_values(sub2ind(size(current_q_values), (1:config.batch_size)', actions)) - targets).^2);
end

function visualize_dqn_results(metrics, config)
    figure('Position', [100, 100, 1400, 800]);
    
    % Subplot 1: Episode Rewards
    subplot(2, 3, 1);
    plot(metrics.episode_rewards, 'b-', 'LineWidth', 1);
    hold on;
    plot(movmean(metrics.episode_rewards, 50), 'r-', 'LineWidth', 2);
    xlabel('Episode');
    ylabel('Cumulative Reward');
    title('DQN Training: Episode Rewards');
    legend('Raw', '50-Episode MA');
    grid on;
    
    % Subplot 2: Latency
    subplot(2, 3, 2);
    plot(metrics.avg_latency, 'b-', 'LineWidth', 1);
    hold on;
    plot(movmean(metrics.avg_latency, 50), 'r-', 'LineWidth', 2);
    xlabel('Episode');
    ylabel('Latency (ms)');
    title('Average Latency');
    legend('Raw', '50-Episode MA');
    grid on;
    
    % Subplot 3: Throughput
    subplot(2, 3, 3);
    plot(metrics.avg_throughput, 'b-', 'LineWidth', 1);
    hold on;
    plot(movmean(metrics.avg_throughput, 50), 'r-', 'LineWidth', 2);
    xlabel('Episode');
    ylabel('Throughput (Mbps)');
    title('Average Throughput');
    legend('Raw', '50-Episode MA');
    grid on;
    
    % Subplot 4: Epsilon Decay
    subplot(2, 3, 4);
    plot(metrics.epsilon_history, 'g-', 'LineWidth', 2);
    xlabel('Episode');
    ylabel('Epsilon');
    title('Exploration Rate (ε) Decay');
    grid on;
    
    % Subplot 5: Training Loss
    if ~isempty(metrics.loss_history)
        subplot(2, 3, 5);
        plot(metrics.loss_history, 'r-', 'LineWidth', 1);
        hold on;
        plot(movmean(metrics.loss_history, 100), 'b-', 'LineWidth', 2);
        xlabel('Training Step');
        ylabel('Loss (MSE)');
        title('DQN Training Loss');
        legend('Raw', '100-Step MA');
        grid on;
    end
    
    % Subplot 6: Performance Comparison
    subplot(2, 3, 6);
    window = 50;
    rewards_smooth = movmean(metrics.episode_rewards, window);
    latency_smooth = movmean(metrics.avg_latency, window);
    throughput_smooth = movmean(metrics.avg_throughput, window);
    
    yyaxis left;
    plot(rewards_smooth, 'b-', 'LineWidth', 2);
    ylabel('Reward');
    
    yyaxis right;
    plot(latency_smooth, 'r-', 'LineWidth', 2);
    ylabel('Latency (ms)');
    
    xlabel('Episode');
    title('Multi-Metric Performance');
    legend('Reward', 'Latency');
    grid on;
    
    sgtitle('DQN-Based BLE Scheduler - Training Results', 'FontSize', 14, 'FontWeight', 'bold');
end

function run_tabular_version()
    % Fallback to standard Q-learning if Deep Learning Toolbox unavailable
    fprintf('Running standard Q-learning implementation...\n\n');
    
    % Run embedded Q-learning
    ble_qlearning_embedded();
end

function ble_qlearning_embedded()
    %% Embedded Q-Learning implementation
    fprintf('=========================================================\n');
    fprintf('  MULTI-DEVICE BLE SCHEDULER - Q-LEARNING\n');
    fprintf('=========================================================\n\n');
    
    % Configuration
    rl_params = struct(...
        'alpha', 0.10, ...
        'gamma', 0.90, ...
        'epsilon', 0.20, ...
        'epsilon_decay', 0.995, ...
        'epsilon_min', 0.05, ...
        'episodes', 200, ...
        'steps_per_episode', 100 ...
    );
    
    fprintf('RL CONFIGURATION:\n');
    fprintf('├─ Learning Rate (α):        %.2f\n', rl_params.alpha);
    fprintf('├─ Discount Factor (γ):      %.2f\n', rl_params.gamma);
    fprintf('├─ Episodes:                 %d\n\n', rl_params.episodes);
    
    % State and action spaces
    num_states = 12;
    num_actions = 27;
    
    actions = struct(...
        'buds', [7.5, 10, 15], ...
        'mouse', [7.5, 10, 15], ...
        'keyboard', [20, 50, 100] ...
    );
    
    % Initialize Q-table
    Q = zeros(num_states, num_actions);
    
    % Metrics
    metrics = struct(...
        'episode_rewards', zeros(rl_params.episodes, 1), ...
        'avg_latency', zeros(rl_params.episodes, 1), ...
        'avg_throughput', zeros(rl_params.episodes, 1) ...
    );
    
    epsilon = rl_params.epsilon;
    
    fprintf('Starting Q-Learning Training...\n');
    fprintf('=========================================================\n\n');
    
    for episode = 1:rl_params.episodes
        state_idx = randi(num_states);
        episode_reward = 0;
        latencies = [];
        throughputs = [];
        
        for step = 1:rl_params.steps_per_episode
            % Epsilon-greedy
            if rand() < epsilon
                action_idx = randi(num_actions);
            else
                [~, action_idx] = max(Q(state_idx, :));
            end
            
            % Decode action
            [b_idx, m_idx, k_idx] = ind2sub([3, 3, 3], action_idx);
            buds_int = actions.buds(b_idx);
            mouse_int = actions.mouse(m_idx);
            kbd_int = actions.keyboard(k_idx);
            
            % Simulate
            [reward, next_state_idx, step_metrics] = simulate_embedded(...
                state_idx, buds_int, mouse_int, kbd_int);
            
            % Q-update
            Q(state_idx, action_idx) = Q(state_idx, action_idx) + ...
                rl_params.alpha * (reward + rl_params.gamma * max(Q(next_state_idx, :)) - Q(state_idx, action_idx));
            
            episode_reward = episode_reward + reward;
            latencies = [latencies, step_metrics.latency];
            throughputs = [throughputs, step_metrics.throughput];
            
            state_idx = next_state_idx;
        end
        
        epsilon = max(rl_params.epsilon_min, epsilon * rl_params.epsilon_decay);
        
        metrics.episode_rewards(episode) = episode_reward;
        metrics.avg_latency(episode) = mean(latencies);
        metrics.avg_throughput(episode) = mean(throughputs);
        
        if mod(episode, 20) == 0
            fprintf('Episode %3d/%d | Reward: %7.2f | Latency: %5.2fms | Throughput: %5.2fMbps\n', ...
                episode, rl_params.episodes, episode_reward, ...
                metrics.avg_latency(episode), metrics.avg_throughput(episode));
        end
    end
    
    fprintf('\n=========================================================\n');
    fprintf('Q-Learning Training Complete!\n');
    fprintf('=========================================================\n\n');
    
    % Visualize
    figure('Position', [100, 100, 1200, 400]);
    
    subplot(1, 3, 1);
    plot(metrics.episode_rewards, 'b-', 'LineWidth', 1);
    hold on;
    plot(movmean(metrics.episode_rewards, 20), 'r-', 'LineWidth', 2);
    xlabel('Episode');
    ylabel('Reward');
    title('Training Rewards');
    legend('Raw', '20-Episode MA');
    grid on;
    
    subplot(1, 3, 2);
    plot(metrics.avg_latency, 'b-', 'LineWidth', 1);
    hold on;
    plot(movmean(metrics.avg_latency, 20), 'r-', 'LineWidth', 2);
    xlabel('Episode');
    ylabel('Latency (ms)');
    title('Average Latency');
    legend('Raw', '20-Episode MA');
    grid on;
    
    subplot(1, 3, 3);
    plot(metrics.avg_throughput, 'b-', 'LineWidth', 1);
    hold on;
    plot(movmean(metrics.avg_throughput, 20), 'r-', 'LineWidth', 2);
    xlabel('Episode');
    ylabel('Throughput (Mbps)');
    title('Average Throughput');
    legend('Raw', '20-Episode MA');
    grid on;
    
    sgtitle('Q-Learning BLE Scheduler Results', 'FontSize', 14, 'FontWeight', 'bold');
    
    % Save
    outputDir = fullfile(getenv('HOME'), 'Desktop');
    if ~exist(outputDir, 'dir')
        mkdir(outputDir);
    end
    outputFile = fullfile(outputDir, 'ble_qlearning_results.mat');
    save(outputFile, 'Q', 'metrics');
    fprintf('✓ Results saved to: %s\n', outputFile);
end

function [reward, next_state_idx, metrics] = simulate_embedded(state_idx, buds_int, mouse_int, kbd_int)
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
    
    % Next state (random transition)
    next_state_idx = randi(12);
    
    % Metrics
    metrics = struct(...
        'latency', total_latency, ...
        'throughput', total_throughput, ...
        'power', power, ...
        'packet_loss', packet_loss ...
    );
end
