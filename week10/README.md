# Week 10

## Workshop: Neural networks
Implemented a neural network with one hidden layer (ReLU, softmax
output) in MATLAB, with my own forward pass, backpropagation and
full-batch gradient descent training loop.

- **Data:** 60 features, 5 activity classes
- **Split:** random 80 % training, 10 % validation, 10 % test
- **Normalisation:** z-score standardisation using statistics from
  the training and validation data (test data excluded)
- **Hyperparameters:** sequential search on the validation set
  (activation function, hidden layer size, epochs, learning rate)
- **Evaluation:** test accuracy, class-wise accuracy, precision
  and confusion matrix
- Requires Deep Learning Tool for visualization and Symbolic Math Toolbox for the symbolic Dirac delta function

**Test accuracy:** 99.1 %

![Confusion matrix](confusion_matrix.png)

File: `workshop3.m`
