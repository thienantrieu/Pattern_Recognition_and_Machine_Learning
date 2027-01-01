# Week 7

## Workshop: Model selection
Compared four classifiers on a three-class problem with three
standardised features and a predefined training/test split
(350 / 150 samples).

- **kNN (k = 3):** own implementation, Euclidean distance
- **Gaussian classifier:** own implementation, quadratic
  discriminant with class-specific covariances
- **Decision tree:** MATLAB `fitctree`
- **Random forest (Bagged trees):** 11 bootstrap trees, majority vote

| Model         | Test accuracy | Class 1 | Class 2 | Class 3 |
|---------------|---------------|---------|---------|---------|
| kNN           | 80.7 %        | 75.5 %  | 91.4 %  | 71.8 %  |
| Bagged trees  | 78.0 %        | 83.0 %  | 91.4 %  | 51.3 %  |
| Gaussian      | 74.7 %        | 79.2 %  | 84.5 %  | 53.8 %  |
| Decision tree | 70.7 %        | 79.2 %  | 74.1 %  | 53.8 %  |

kNN had the highest test accuracy, mainly thanks to class 3, the
smallest class. The margin over bagged trees was only 4 test samples.

Full analysis: [workshop_eval.pdf](workshop_eval.pdf)

File: `workshop.m`
