function[traindata,valdata] = z_score_norm(traindata,valdata)
% Mean variance/Z-score normalization
% Inputs:
% traindata         Original training data
% valdata           Original validation/test data

% Output:
% traindata         Normalized training data
% valdata           Normalized validation/test data

mu = mean(traindata,1);
sd = std(traindata,0,1);

traindata = (traindata - mu)./sd;
valdata = (valdata - mu)./sd;
end
