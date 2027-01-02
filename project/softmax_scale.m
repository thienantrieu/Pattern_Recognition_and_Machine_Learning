function[traindata,valdata] = softmax_scale(traindata,valdata)
% Softmax normalization
% Inputs:
% traindata         Original training data
% valdata           Original validation/test data

% Output:
% traindata         Normalized training data
% valdata           Normalized validation/test data

mu = mean(traindata,1);
sd = std(traindata,0,1)+eps;

traindata = (traindata - mu)./sd;
valdata = (valdata - mu)./sd;

traindata = 1./(1+exp(-traindata));
valdata = 1./(1+exp(-valdata));
end
