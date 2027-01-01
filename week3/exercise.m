clearvars
close all
clc

load("t031.mat")

n = length(X)*(2/3);

traindata = X(:,1:n);
trainclass = y(1:n)';

testdata = X(:,n+1:end);

Y = zeros([2,8]);

for k = 1:length(Y)
    testclass = knn(trainclass,traindata, testdata,k);
    Y(:,k) = [sum(abs(testclass-y(n+1:end)')),k];
end
Y

function testclass = knn(trainclass,traindata, testdata,k)
testclass = zeros([length(testdata),1]);

for i = 1:length(testdata)
    pred_label = 0;
    test_sample = testdata(:,i);
    distances = zeros(size(trainclass));

    for j = 1:length(traindata)
        distances(j) = sqrt(sum((test_sample-traindata(:,j)).^2));
    end

    [smallest_distances,index] = mink(distances,k);
    label_1 = sum(trainclass(index)==1);
    label_2 = sum(trainclass(index)==2);

    if label_1 > label_2
        pred_label = 1;
    elseif label_2 > label_1
        pred_label = 2;
    elseif label_1==label_2
         label_1 = sum(trainclass(index(1:end-1))==1);
         label_2 = sum(trainclass(index(1:end-1))==2);
        if label_1 > label_2
            pred_label = 1;
        elseif label_2 > label_1
            pred_label = 2;
        end
    end
    testclass(i) = pred_label;
end
end
