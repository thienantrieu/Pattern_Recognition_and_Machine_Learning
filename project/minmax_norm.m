function[traindata, valdata] = minmax_norm(traindata,valdata)
% Min-max normalization
% Inputs:
% traindata         Original training data
% valdata           Original validation/test data

% Output:
% traindata         Normalized training data
% valdata           Normalized validation/test data

valdata = (valdata-min(traindata,[],1))./(max(traindata,[],1)-min(traindata,[],1)+eps);
traindata = (traindata-min(traindata,[],1))./(max(traindata,[],1)-min(traindata,[],1)+eps);
end
