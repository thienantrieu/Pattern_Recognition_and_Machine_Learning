clearvars 
close all
clc

% Script to run k-fold cross validation with k=5
rng('default')
k_fold=5;

% Loading data  
full_data = cell(1,10);

% https://se.mathworks.com/matlabcentral/answers/809960-loading-multiple-files-into-matlab
% https://se.mathworks.com/matlabcentral/answers/249084-how-can-i-start-a-matlab-for-loop-variable-with-001-instead-of-1
% https://stackoverflow.com/questions/67009088/how-to-load-and-run-multiple-mat-files-in-matlab#:~:text=A%20very%20easy%20method%20%2C%20just%20select%20all,a%20structure%20called%20matData.%20matFileName%20%3D%20sprintf%28%27mat%25d.mat%27%2C%20k%29%3B

for i = 1:10
    full_data{i} = cell(1,100);
    for j = 1:100
        filename = fullfile('training_data',sprintf('stroke_%d_%04d.mat',i-1,j));
        full_data{i}{j} = struct2cell(load(filename));
    end
end

% Li, Y. (2010, April). Protractor: a fast and accurate gesture recognizer. 
% In Proceedings of the SIGCHI conference on Human Factors in computing systems (pp. 2169-2172).

% Calculating the mean draw length to determine the interpolation points
lengths = [];
for i = full_data
    for j = 1:100
        lengths(end+1) = size(i{1}{j}{1},1);
    end
end
interp_p = round(mean(lengths));

data = [];
dataclass = [];

data_class = 0;
for i = full_data
    % Data interpolation so that data can be flattened for storing data
    % in 2D matrix
    for j = 1:100
        d = i{1}{j}{1};
        dd = interp_digit_c(d,interp_p,'spline');
        data(end+1,:) = dd(:);
        dataclass(end+1) = data_class;
    end
    data_class = data_class+1;
end

dataclass = dataclass';

% one-hot
one_hot = zeros(length(dataclass),length(unique(dataclass)));
for i = 1:length(unique(dataclass))
    one_hot(:,i) = dataclass == i-1;
end
one_hot = double(one_hot);

% Activation functions
% Activation function 1 (ReLU function)
a1 = @(x) max(0,x);
d1 = @(x) x>0;

% Activation function 2 (Swish function)
a2 = @(x) x.*(1./(1+exp(-1.*x)));
d2 = @(x) (x+sinh(x)) ./ (4*cosh(x./2).^2)+1/2;

% Activation function 3 (Tanh function)
a3 = @(x) tanh(x);
d3 = @(x) 1-tanh(x).^2;

% Activation function 4 (Sigmoid function)
a4 = @(x) 1./(1+exp(-x));
d4 = @(x) 1./(1+exp(-x)).*(1-1./(1+exp(-x)));

% Activation function 5 (Sinusoid function)
a5 = @(x) sin(x);
d5 = @(x) cos(x);

lr = 0.3;
epochs = 2000;

normFun = {@(x,y,~) deal(x,y), @minmax_norm,@z_score_norm, @softmax_scale};
feat_extract = {@(x,y,~) deal(x,y), @pca_digit, @non_nmf};

a = {a1,a2,a3,a4,a5};
d = {d1,d2,d3,d4,d5};
dimsList = [15, 20, 25];
nWeights = [15, 20, 25];

dist_param = ["euclidean", "cityblock","chebychev","cosine","correlation"];
k = [1 3 5 7 9];

cv = cvpartition(dataclass,'KFold',k_fold);
NN_acc = nan(cv.NumTestSets, length(dimsList), length(feat_extract), length(normFun), numel(nWeights), length(a));
kNN_acc = nan(cv.NumTestSets, length(dimsList), length(feat_extract), length(normFun), length(k), length(dist_param));

for cv_i = 1:k_fold
    train_i = training(cv,cv_i);  
    val_i = test(cv,cv_i);

    traindata = data(train_i,:);  
    valdata = data(val_i,:);

    trainclass = dataclass(train_i);
    valclass = dataclass(val_i);

    for dim_i = 1:length(dimsList)
        % Feature extraction dimensions
        dims = dimsList(dim_i);

        for extract_i = 1:length(feat_extract)
            % Feature extraction

            % Skip if no feature extraction and feature extraction
            % dimensions are more than 1 so there are no repetitions
            if extract_i == 1 && dim_i > 1
                continue
            end
            [r_train, r_val] = feat_extract{extract_i}(traindata, valdata, dims);
            for n_i = 1:length(normFun)
                % Normalization
                [norm_train,norm_val] = normFun{n_i}(r_train,r_val);
                for w_i = 1:length(nWeights)
                    % Number of weights
                    for a_i = 1:length(a)
                        % Activation function

                        % Neural network
                        [~,~,~,~,r] = trainNN(norm_train, one_hot(train_i,:), nWeights(w_i), a{a_i}, d{a_i}, lr, epochs, norm_val, one_hot(val_i,:));
                        NN_acc(cv_i,dim_i,extract_i,n_i,w_i,a_i) = r(end,4);
                    end
                end

                for k_i = 1:length(k)
                    % k closest points
                    for dist_i = 1:length(dist_param)
                        % Distance metric parameter

                        % kNN
                        preds = knn_digits(norm_train, norm_val, trainclass, k(k_i), dist_param(dist_i));
                        kNN_acc(cv_i,dim_i,extract_i,n_i,k_i,dist_i) = sum(preds==valclass)/length(valclass);
                    end
                end
            end
        end
    end
end

save cv_results.mat NN_acc kNN_acc

%%
clearvars
close all
clc

load("cv_results.mat")

mNN = squeeze(mean(NN_acc,1,'omitnan'));
mKNN = squeeze(mean(kNN_acc,1,'omitnan'));

stdNN = squeeze(std(NN_acc,[],1,'omitnan'));
stdKNN = squeeze(std(kNN_acc,[],1,'omitnan'));

%%
clearvars
close all
clc

% Pooled 5-Fold CV Confusion Matrix

rng('default');
k_fold = 5;

full_data = cell(1, 10);
for i = 1:10
    full_data{i} = cell(1, 100);
    for j = 1:100
        filename = fullfile('training_data', sprintf('stroke_%d_%04d.mat', i-1, j));
        full_data{i}{j} = struct2cell(load(filename));
    end
end

lengths = [];
for i = full_data
    for j = 1:100
        lengths(end+1) = size(i{1}{j}{1}, 1);
    end
end
interp_p = round(mean(lengths));

data_c = [];
data_t = [];
data_p = [];
dataclass = [];
data_class = 0;
for i = full_data
    for j = 1:100
        d = i{1}{j}{1};
        ddc = interp_digit_c(d, interp_p,'spline');
        data_c(end+1,:) = ddc(:);

        ddt = interp_digit_t(d, interp_p);
        data_t(end+1,:) = ddt(:);

        ddp = interp_digit_c(d, interp_p,'pchip');
        data_p(end+1,:) = ddp(:);
        dataclass(end+1) = data_class;
    end
    data_class = data_class + 1;
end
dataclass = dataclass';

cv = cvpartition(dataclass, 'KFold', k_fold);

fold_true_c = [];
fold_preds_c = [];
fold_acc_c = zeros(k_fold, 1);

fold_true_t = [];
fold_preds_t = [];
fold_acc_t = zeros(k_fold, 1);

fold_true_p = [];
fold_preds_p = [];
fold_acc_p = zeros(k_fold, 1);

for cv_i = 1:k_fold
    train_i = training(cv, cv_i);
    val_i = test(cv, cv_i);

    traindata_c = data_c(train_i, :);
    valdata_c = data_c(val_i, :);

    traindata_t = data_t(train_i, :);
    valdata_t = data_t(val_i, :);

    traindata_p = data_p(train_i, :);
    valdata_p = data_p(val_i, :);

    trainclass = dataclass(train_i);
    valclass = dataclass(val_i);

    preds_c = knn_digits(traindata_c, valdata_c, trainclass, 1, "correlation");
    preds_t = knn_digits(traindata_t, valdata_t, trainclass, 1, "correlation");
    preds_p = knn_digits(traindata_p, valdata_p, trainclass, 1, "correlation");

    fold_true_c  = [fold_true_c; valclass(:)];
    fold_preds_c = [fold_preds_c; preds_c(:)];
    fold_acc_c(cv_i) = sum(preds_c==valclass)/length(valclass);

    fold_true_t  = [fold_true_t; valclass(:)];
    fold_preds_t = [fold_preds_t; preds_t(:)];
    fold_acc_t(cv_i) = sum(preds_t==valclass)/length(valclass);

    fold_true_p  = [fold_true_p; valclass(:)];
    fold_preds_p = [fold_preds_p; preds_p(:)];
    fold_acc_p(cv_i) = sum(preds_p==valclass)/length(valclass);
end

fold_acc_c
fold_acc_t
fold_acc_p

fprintf('Mean 5-fold CV accuracy spline interpolation: %.4f (std: %.4f)\n', mean(fold_acc_c), std(fold_acc_c));
fprintf('Mean 5-fold CV accuracy time interpolation: %.4f (std: %.4f)\n', mean(fold_acc_t), std(fold_acc_t));
fprintf('Mean 5-fold CV accuracy pchip interpolation: %.4f (std: %.4f)\n', mean(fold_acc_p), std(fold_acc_p));

confusionchart(fold_true_c, fold_preds_c);
title('5-Fold CV Confusion Matrix (1-NN, Correlation) spline interpolation');

figure()
confusionchart(fold_true_t, fold_preds_t);
title('5-Fold CV Confusion Matrix (1-NN, Correlation) time interpolation');

figure()
confusionchart(fold_true_p, fold_preds_p);
title('5-Fold CV Confusion Matrix (1-NN, Correlation) pchip interpolation');

