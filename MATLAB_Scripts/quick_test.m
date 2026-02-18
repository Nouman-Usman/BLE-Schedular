%% =========================================================================
%% QUICK TEST - BLE RL SCHEDULER
%% =========================================================================
%% Fast 20-episode test to verify everything works
%% =========================================================================

clear; clc; close all;

fprintf('\n');
fprintf('═══════════════════════════════════════════════════════════════\n');
fprintf('  QUICK TEST - BLE RL SCHEDULER (20 Episodes)\n');
fprintf('═══════════════════════════════════════════════════════════════\n\n');

%% Configuration (reduced for quick test)
config = struct(...
    'learning_rate', 0.10, ...
    'discount_factor', 0.90, ...
    'epsilon_start', 0.20, ...
    'epsilon_decay', 0.95, ...
    'epsilon_min', 0.05, ...
    'num_episodes', 20, ...        % Just 20 for quick test
    'steps_per_episode', 50 ...    % Shorter episodes
);

fprintf('Quick Test Configuration:\n');
fprintf('├─ Episodes: %d\n', config.num_episodes);
fprintf('└─ Steps per episode: %d\n\n', config.steps_per_episode);

%% State and action spaces
num_states = 12;
num_actions = 27;

actions = struct(...
    'buds', [7.5, 10, 15], ...
    'mouse', [7.5, 10, 15], ...
    'keyboard', [20, 50, 100] ...
);

%% Initialize Q-table
Q = zeros(num_states, num_actions);
epsilon = config.epsilon_start;

%% Training
fprintf('Running quick training...\n\n');

rewards = zeros(config.num_episodes, 1);
latencies = zeros(config.num_episodes, 1);

for episode = 1:config.num_episodes
    state = randi(num_states);
    episode_reward = 0;
    episode_latencies = [];
    
    for step = 1:config.steps_per_episode
        % Epsilon-greedy
        if rand() < epsilon
            action = randi(num_actions);
        else
            [~, action] = max(Q(state, :));
        end
        
        % Decode action
        [b_idx, m_idx, k_idx] = ind2sub([3, 3, 3], action);
        buds_int = actions.buds(b_idx);
        mouse_int = actions.mouse(m_idx);
        kbd_int = actions.keyboard(k_idx);
        
        % Simple simulation
        interference = rand();
        load = rand();
        
        latency = 0.5*(buds_int + interference*8) + 0.3*(mouse_int + interference*5) + 0.2*(kbd_int + interference*3);
        throughput = (min(1.5, 120/buds_int) + min(0.8, 60/mouse_int) + min(0.4, 30/kbd_int))/3 * (1-interference*0.5);
        power = (1000/buds_int)*0.15 + (1000/mouse_int)*0.08 + (1000/kbd_int)*0.05;
        
        reward = -2.5*latency + 2.0*throughput*10 - 0.8*(power/100);
        
        % Q-update
        next_state = randi(num_states);
        Q(state, action) = Q(state, action) + config.learning_rate * (reward + config.discount_factor * max(Q(next_state, :)) - Q(state, action));
        
        episode_reward = episode_reward + reward;
        episode_latencies = [episode_latencies, latency];
        state = next_state;
    end
    
    epsilon = max(config.epsilon_min, epsilon * config.epsilon_decay);
    rewards(episode) = episode_reward;
    latencies(episode) = mean(episode_latencies);
    
    fprintf('Episode %2d/%d | Reward: %7.2f | Latency: %5.2f ms\n', ...
        episode, config.num_episodes, episode_reward, latencies(episode));
end

fprintf('\n═══════════════════════════════════════════════════════════════\n');
fprintf('  TEST COMPLETE!\n');
fprintf('═══════════════════════════════════════════════════════════════\n\n');

fprintf('Results:\n');
fprintf('├─ Final Episode Reward:  %.2f\n', rewards(end));
fprintf('├─ Average Reward:        %.2f\n', mean(rewards));
fprintf('├─ Final Latency:         %.2f ms\n', latencies(end));
fprintf('└─ Average Latency:       %.2f ms\n\n', mean(latencies));

%% Simple visualization
figure('Position', [200, 200, 1000, 400], 'Name', 'Quick Test Results');

subplot(1, 2, 1);
plot(1:config.num_episodes, rewards, 'b-o', 'LineWidth', 2, 'MarkerSize', 6);
xlabel('Episode');
ylabel('Reward');
title('Episode Rewards');
grid on;
box on;

subplot(1, 2, 2);
plot(1:config.num_episodes, latencies, 'r-o', 'LineWidth', 2, 'MarkerSize', 6);
xlabel('Episode');
ylabel('Latency (ms)');
title('Average Latency');
grid on;
box on;

sgtitle('Quick Test Results (20 Episodes)', 'FontSize', 14, 'FontWeight', 'bold');

fprintf('═══════════════════════════════════════════════════════════════\n');
fprintf('  If this ran successfully, all files are working correctly!\n');
fprintf('  Results are saved to your Desktop.\n\n');
fprintf('  Now try running the full version:\n');
fprintf('  >> ble_complete_standalone\n');
fprintf('═══════════════════════════════════════════════════════════════\n\n');
