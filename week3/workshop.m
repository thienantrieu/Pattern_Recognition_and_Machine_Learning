%% Initialisation
clearvars
close all
clc

rng('default'); % if reproducibility of results is needed

% Data onboarding
% Load the data
load("ws1_data1.mat")

% Find out how the data oriented and determine the sizes
[r_X, c_X] = size(X);
fprintf('%0.f samples, %0.f features and %0.f classes \n',[r_X,c_X,length(unique(y))])

% Visualise the data
% Fourth dimension color
scatter3(X(:,1),X(:,2),X(:,3),40,X(:,4))
colorbar
grid on
title('Original data visualization')

% Optional: Feature extraction
% by SVD
[U,S,~] = svd(X-mean(X),'econ');

X1 = U(:,1:c_X-1)*S(1:c_X-1,1:c_X-1);

% by PCA
% Covariance 
cov_X = cov(X);

% eigenvectors and eigenvalues
[V, D] = eig(cov_X);
[d,ind] = sort(diag(D),'descend');
Ds = D(ind,ind);

% Loadings Vs
Vs = V(:,ind);
pca_components = Vs(:,1:c_X-1);

X2 = (X-mean(X))*pca_components;

R = corrcoef(X);

figure
nexttile()
heatmap(R)
title('Correlation matrix')
% High correlation so PCA is useful

orig_X = X;
X = X2;

nexttile()
biplot(pca_components,'Scores',X,'VarLabels',["column 1" "column 2" "column 3" "column 4"])
title('Loadings visualization')

nexttile()
plot(1:length(diag(Ds)), diag(Ds)/sum(Ds,'all'))
title('Scree plot')
grid on

nexttile()
plot(1:length(diag(Ds)), cumsum(diag(Ds)/sum(Ds,'all')))
title('Cumulative eigenvalues')
grid on
% Last principal component has very low eigenvalue so it can be dropped

% Data division
% Random shuffling of the data
random_i = randperm(length(y));

n = round(length(X)*(2/3));

% Split the data for supervised learning
traindata = X(random_i(1:n),:);
trainclass = y(random_i(1:n));

testdata = X(random_i(n+1:end),:);
testclass = y(random_i(n+1:end));

y_1i = find(trainclass==1);
y_2i = find(trainclass==2);

% Feature selection
% Enumerate the feature combinations according to the desired number of features
[row, column] = size(orig_X);

combinations_nk = nchoosek([1:column],2);
[nk_row, ~] = size(combinations_nk);
fprintf('Number of combinations of two features from original matrix %0.f \n',nk_row)

% Evaluate the goodness of the combinations
mean1 = mean(traindata(y_1i,:))';
mean2 = mean(traindata(y_2i,:))';

[row, column] = size(X);

combinations_nk = nchoosek([1:column],2);
[nk_row, ~] = size(combinations_nk);

fdr = {};
i1 = 1;
for i = 1:nk_row
    fdr{i1,1} = combinations_nk(i,:); 
    fdr{i1,2} = (mean1(combinations_nk(i,:)) - mean2(combinations_nk(i,:)))'* inv(cov(traindata(y_1i,combinations_nk(i,:))) + cov(traindata(y_2i,combinations_nk(i,:)))) *(mean1(combinations_nk(i,:)) - mean2(combinations_nk(i,:)));
    i1 = i1+1;
end

% Choose the best or one of the best combinations
[~,index] = max([fdr{:,2}]);

% Keep only the relevant/exclude the extra features
traindata = traindata(:,fdr{index});
testdata  = testdata(:,fdr{index});

% Visualise the feature data
figure
plot(traindata(:,1),traindata(:,2),'o')
xlabel(['PC', num2str(fdr{index}(1))])
ylabel(['PC', num2str(fdr{index}(2))])
grid on
title('Feature data visualization')

% Optional: Data normalisation
% Min-max normalisation
t1_max = max(traindata(:,1));
t1_min = min(traindata(:,1));

t2_max = max(traindata(:,2));
t2_min = min(traindata(:,2));

normalised_traindata1 = [(traindata(:,1)-t1_min) /(t1_max-t1_min), (traindata(:,2)-t2_min)/(t2_max-t2_min)];
normalised_testdata1 = [(testdata(:,1)-t1_min) /(t1_max-t1_min), (testdata(:,2)-t2_min)/(t2_max-t2_min)];

% Mean variance normalisation
t1_avg = mean(traindata(:,1));
t2_avg = mean(traindata(:,2));

t1_std = std(traindata(:,1));
t2_std = std(traindata(:,2));

normalised_traindata2 = [(traindata(:,1)-t1_avg) /t1_std, (traindata(:,2)-t2_avg)/t2_std];
normalised_testdata2 = [(testdata(:,1)-t1_avg) /t1_std, (testdata(:,2)-t2_avg)/t2_std];

% Softmax scaling
normalised_traindata3 = 1./(1+exp(-normalised_traindata2));
normalised_testdata3 = 1./(1+exp(-normalised_testdata2));

traindata = normalised_traindata2;
testdata = normalised_testdata2;

% Learn the linear classifier parameters
% Estimate the model parameters using the Perceptron cost or the least-squares method
traindata_recode = [traindata, ones(length(traindata),1)];
testdata_recode = [testdata, ones(length(testdata),1)];

[train_r, train_c] = size(traindata_recode);
iters = 1000;
weights = zeros([train_c 1]);
lr = 0.01;

% Activation function
f = @(x) (x > 0)+1;

% Learn weights
for i = 1:iters
    for j = 1:train_r
        linear_output = traindata_recode(j,:)*weights;
        y_pred = f(linear_output);

        % Perceptron update rule
        update = lr*(trainclass(j)-y_pred);
        weights = weights + update*traindata_recode(j,:)';
    end
end

% Linear classification
% Classify the test set samples using the model
x0_1 = min([traindata(:,1); testdata(:,1)]);
x0_2 = max([traindata(:,1); testdata(:,1)]);

x1_1 = (-weights(1)*x0_1 - weights(3))/weights(2);
x1_2 = (-weights(1)*x0_2 - weights(3))/weights(2);

figure
hold on
for i = 1:length(testdata)
    if testclass(i)==1
        plot(testdata(i,1),testdata(i,2),'b*')
    else
        plot(testdata(i,1),testdata(i,2),'r*')
    end
end

for i = 1:length(traindata)
    if trainclass(i) == 1
        plot(traindata(i,1),traindata(i,2),'bo')
    else
        plot(traindata(i,1),traindata(i,2),'ro')
    end
end
plot([x0_1, x0_2], [x1_1, x1_2],'k')
grid on
title('Perceptron classification')

linear_output = testdata_recode*weights;
y_pred = f(linear_output);

% Performance evaluation
% Provide the classification accuracy
total_pred = length(testclass);
correct_pred = total_pred - sum(abs(testclass-y_pred));

accuracy = correct_pred/total_pred *100

% Optional: Study the confusion matrix
figure
confusionchart(testclass,y_pred)
title('Confusion matrix')
% predicted label 1 for label 1 20
% predicted label 2 for label 2 13
% predicted label 2 for label 1 0
% predicted label 1 for label 2 0
