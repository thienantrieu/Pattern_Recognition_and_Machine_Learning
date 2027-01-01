# Week 13

## Workshop: Reinforcement learning
Trained an agent to play Snake with tabular Q-learning and an
epsilon-greedy policy, using a course-provided MATLAB template.

- 64 states (obstacle and fruit directions), 3 actions
- Rewards: fruit +10, game over -12, other moves -0.025
- 20,000 episodes, learning rate 0.3, discount 0.8
- Epsilon decreased linearly from 1 to 0.01
- Requires the course files `Snake.m` and `SnakeGame.m`
  (not included in this repository)

**Highest score during training:** 38

File: `workshop3.m`
