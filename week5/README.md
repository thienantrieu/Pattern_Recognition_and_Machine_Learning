# Week 5

## Homework: Support vector machine
Implemented a linear soft-margin support vector machine (SVM) for a
two-class problem by solving the dual optimisation problem with
MATLAB's `quadprog` (C = 1000).

- Computed the weight vector and bias from the Lagrange multipliers
- Counted the support vectors for each class
- Requires the Optimization Toolbox

File: `homework.m`

## Exercise: Non-linear support vector machine
Implemented a nonlinear support vector machine (SVM) with a
second-order polynomial kernel, K(x, z) = (xᵀz + 1)², for a
two-class problem with 2D data.

- Solved the dual optimisation problem with `quadprog` (C = 1000)
- Counted the support vectors for each class
- Classified samples with the kernel-based discriminant function
- Built on the course-provided template

File: `exercise.m`
