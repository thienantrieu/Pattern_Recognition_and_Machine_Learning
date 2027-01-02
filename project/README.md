# Course Project: Air-Drawn Digit Recognition

Classifies digits 0–9 from 3D fingertip trajectories recorded with
a Leap Motion sensor. Individual project.

## Method
- Consecutive duplicate points removed
- Arc-length spline interpolation to 55 points (165 features)
- 1-nearest-neighbour classifier with correlation distance

## Results
5-fold cross-validation accuracy: **97.4 ± 1.4 %** (1,000 strokes).
The configuration was selected using the same folds, so this is
likely a slightly optimistic estimate.

Also compared: kNN variants, a one-hidden-layer neural network,
PCA, NMF and several normalisations.
See the [full report](project_report.pdf).

The training data is not included. To run the classifier, you need
the course data set.

![Confusion matrix](images/confusion_matrix.png)
![Raw stroke](images/raw_stroke.png)
![Interpolated stroke](images/interpolated_stroke.png)
