# Week 3

## Homework: Feature Processing
1. Computed the Fisher discriminant ratio (FDR) to evaluate how well
   features, individually and jointly, separate two classes in a
   two-dimensional feature space.
2. Normalised two-dimensional data using min-max scaling,
   standardisation (z-score) and sigmoidal (logistic) scaling.
   
File: `homework.m`

## Exercise: Nearest-Neighbour Classifier
Implemented a k-nearest-neighbour (kNN) classifier with Euclidean
distance for a two-class problem on a 9-dimensional data set.
The data was split without shuffling into training (first 2/3,
466 samples) and test (remaining 1/3) sets. Of the values k = 1–8,
k = 3 gave the best test result (smallest k if tied). Ties are resolved by decreasing k.

File: `exercise.m`

## Workshop: Features and Elementary Classification
Implemented a linear classifier trained with the Perceptron rule
for a two-class problem with four original features.

- **Feature extraction:** PCA, keeping three principal components
- **Data split:** random 2/3 training, 1/3 test (fixed seed)
- **Feature selection:** best pair of components by Fisher
  discriminant ratio (FDR), evaluated on the training set
- **Normalisation:** z-score standardisation using training set
  statistics
- **Result:** 100 % accuracy on the test set (33 samples)

File: `workshop.m`
