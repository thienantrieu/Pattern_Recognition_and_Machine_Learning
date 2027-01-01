clearvars
close all
clc

load('t024.mat')

rng('default')

random_i = randperm(length(y));

% Split 2/3
n = round(length(y)*(2/3));

% Split the data 
traindata = X(random_i(1:round(n)),:)';
trainclass = y(random_i(1:round(n)))';

data = X(random_i(n+1:end),:)';
testclass = y(random_i(n+1:end))';

for h = [0.1 0.5 1 2 5]
    C = kdclassify(traindata, trainclass, data, h);
    accuracy = (length(C) - sum(C ~= testclass))/length(C);
    fprintf('h = %.1f  accuracy = %.5f\n', h, accuracy);
end

function[C] = kdclassify(traindata,trainclass,data,h)
l = size(traindata,1);
classes = unique(trainclass);
n_samples = size(data,2);
P = zeros(length(classes),n_samples);

for i = 1:length(classes)
    x = traindata(:,trainclass==classes(i));
    N = size(x,2);

    for j = 1:n_samples
        distances = (x-data(:,j))/h;
        phi = prod((1/(sqrt(2*pi)))*exp(-distances.^2/2));
        P(i,j) = (1/h^l)*(1/N)*sum(phi);
    end
end
[~,C] = max(P,[],1);
end