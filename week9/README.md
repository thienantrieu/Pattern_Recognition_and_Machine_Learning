# Week 9

## Homework: Non-parametric probability density estimation
- Implemented a k-nearest-neighbour density estimator for 1D data
- Chose k from {5, 10, 20, 40} by the KL divergence (as defined in
  the assignment) to a normal distribution fitted by maximum
  likelihood
- Compared the kNN estimate with a Gaussian kernel density estimate
  (bandwidth by Silverman's rule) and a histogram

![Density estimates](density_estimates.png)

File: `homework.m`

## Exercise: Mixture model
Implemented the expectation maximisation (EM) algorithm in MATLAB
to fit multivariate Gaussian mixture models.

- Full covariance matrix for each component
- Means initialised from randomly chosen samples (fixed seed)
- Experimented with J = 1–6 components on 2D data
- Visualised the components as covariance ellipses (2σ)
- Built on the course-provided template

File: `exercise.m`
