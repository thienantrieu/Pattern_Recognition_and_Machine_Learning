# Week 6

## Homework: Decision trees
Calculated the entropy-based information gain of three features
(author, thread and length) to choose which one to test at the
root node of a decision tree. The target class is the user's
action (reads or skips).
   
File: `homework.m`

## Exercise: 
Implemented a random forest with bootstrap sampling and majority
voting, using MATLAB's `fitctree` to train the individual trees
(random subset of about $\sqrt{p}$ of the p features at each split).

- Compared test accuracy against a single decision tree
- Data split: random 2/3 for training, 1/3 for testing
- Used 20–100 % of the training set and 5–101 trees
- Repeated the experiment over five random splits
- Requires the Statistics and Machine Learning Toolbox

File: `exercise.m`
