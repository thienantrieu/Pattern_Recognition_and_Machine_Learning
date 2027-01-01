# Week 11

## Homework:  Multilayer perceptron
Completed a MATLAB implementation of a shallow multilayer
perceptron for binary classification, based on the course template.

- One hidden layer (5 ReLU neurons), linear output layer
- Full-batch gradient descent with cross-entropy loss
- Experimented with three small 2D data sets
- z-score standardisation was needed for good learning on data
  sets 1 and 3
- Reported accuracies are training accuracies

File: `homework.m`

## Exercise: Markov model
- Calculated the probabilities of words under a first-order Markov
  model with four states (a, c, e, t)
- Implemented a word generator using only uniform random numbers
- Generated one million 3-letter words and compared the observed
  frequencies with the calculated probabilities

| Word | Probability |
|------|-------------|
| cat  | 0.024       |
| eat  | 0.030       |
| act  | 0.048       |
| tea  | 0.120       |

The observed frequencies agreed with these to about three decimals,
as expected from a correct sampler.

File: `exercise.m`
