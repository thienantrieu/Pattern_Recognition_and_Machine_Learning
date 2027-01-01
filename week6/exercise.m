clearvars
close all
clc

load('arrhythmia.mat')
rng('default')

n_size = [0.2, 0.4, 0.6, 0.8, 1];
trees = [5, 11, 21, 51, 101];

% Split 2/3
n = round(length(Y)*(2/3));

for k = 1:5
    % Random shuffling of the data
    random_i = randperm(length(Y));
    nexttile
    hold on
    for i = n_size
        % Split the data for supervised learning
        traindata = X(random_i(1:round(n*i)),:);
        trainclass = Y(random_i(1:round(n*i)));

        testdata = X(random_i(n+1:end),:);
        testclass = Y(random_i(n+1:end));

        % Single tree
        T = fitctree(traindata,trainclass);
        labels = predict(T,testdata);
        accuracy1 = sum(labels==testclass)/length(testclass);

        for j = trees
            accuracy2 = random_forest(traindata,trainclass, testdata,testclass,j);
            if accuracy2>accuracy1
                plot(i*100,j,'ro')
            elseif accuracy1>accuracy2
                plot(i*100,j,'bo')
            else
                plot(i*100,j,'ko')
            end
        end
    end
    xlabel('Percent of training data')
    ylabel('Trees')
    grid on
end


function accuracy = random_forest(traindata,trainclass, testdata,testclass, trees)
[row_train, column_train] = size(traindata);
[row_test, ~] = size(testdata);
M = round(sqrt(column_train));

predictions = zeros([row_test, trees]);

for i = 1:trees
    idx = randi([1,row_train],[row_train,1]);
    rt = fitctree(traindata(idx,:),trainclass(idx),'NumVariablesToSample',M);
    predictions(:,i) = predict(rt,testdata);
end

accuracy = sum(mode(predictions,2)==testclass)/length(testclass);
end