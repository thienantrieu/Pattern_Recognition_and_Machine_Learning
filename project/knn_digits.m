function preds = knn_digits(traindata, testdata, trainclass, k, dist)
% K-Nearest Neighbor classifier
% Inputs:
% traindata     Training data
% testdata      Validation/test data
% trainclass    Training data class labels
% k             k closest points
% dist          Distance metric parameter

% Outputs:
% preds         Predictions

distances = pdist2(testdata, traindata, dist); 
[~, idx] = mink(distances, k, 2);
preds = mode(trainclass(idx), 2);
end
