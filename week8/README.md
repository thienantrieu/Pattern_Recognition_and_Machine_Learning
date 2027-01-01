# Week 8

## Homework: Statistical classification and parameter estimation
1. Determined where the decision boundary between two bivariate
   Gaussian classes (shared isotropic covariance, unequal priors)
   crosses the line through the class means.
2. Estimated the parameters of a univariate normal distribution:
   - unknown mean: sample mean and unbiased variance
   - known mean (μ = 1): maximum likelihood variance

File: `homework.m`

## Exercise: Nonparametric estimation
Implemented a statistical classifier using Gaussian kernel density
estimates of the class-conditional probability densities.

- Each sample is assigned to the class with the highest estimated
  density (class priors are not included)
- Random 2/3 training and 1/3 test split with a fixed seed
- Compared kernel widths h = 0.1, 0.5, 1, 2 and 5

File: `exercise.m`
