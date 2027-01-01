clearvars
close all
clc

% Run function after implementing all missing pieces and try to find the
% best values for 
% episodes, learning_rate, discount, start_exploration, end_exploration

rng('default')
episodes = 20000;
start_exploration = 1;
end_exploration = 0.01;
learning_rate = 0.3;
discount = 0.8;

% Highest score: 38

[Q, scores] = Q_learning(SnakeGame(), episodes, learning_rate, discount, start_exploration, end_exploration, -10);

function [Q, scores] = Q_learning(game, episodes, learning_rate, discount, start_exploration, end_exploration, render_from_episode)

Q = zeros(64, 3);

scores = [];
epsilons = linspace(start_exploration, end_exploration, episodes);
for episode = 1:episodes
    epsilon = epsilons(episode);
    game = game.init_game();
    state = game.get_state();
    old_state = state;
    continues = true;
    while(continues)

        % Implement Q-learning algorithm
        % You can update the game as follows:
        action = choose_action(Q,old_state,epsilon);
        [game, continues, reward, state] = game.step(action);

        % Where `action` is a number from 1 to 3 specifying the action (1 - turn left, 2 - keep straight, 3 - turn right)
        % `continues` is a boolean specifying if the game continues or is the game over
        % `reward` is a boolean value specifying whether the snake ate the fruit during the last update
        % `state` is a number from 1 to 64 encoding the state that is available to the snake (relative goal and obstacle positions)

        if continues == false
            reward = -12;
        elseif reward == true
            reward = 10;
        else
            reward = -0.025;
        end

        Q = update_Q(Q, old_state, state, action, reward, learning_rate, discount);
        old_state = state;

        scores(end+1) = game.score();
        if episode >= mod(render_from_episode, episodes+1)
            game.render(episode, max(scores));
            pause(1/30)
        end
    end
end
end

function action = choose_action(Q, state, epsilon)
if epsilon > rand()
    action = randi([1,3]);
else
   [~,action] = max(Q(state,:)); 
end
end

function Q = update_Q(Q, old_state, state, action, reward, learning_rate, discount)
Q(old_state,action) = Q(old_state,action) + learning_rate*(reward + discount * max(Q(state,:))-Q(old_state,action));
end
