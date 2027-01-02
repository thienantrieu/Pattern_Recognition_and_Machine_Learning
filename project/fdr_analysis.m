clearvars 
close all
clc

% Script for visualizing PCA
rng('default')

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

traindata = [];
trainclass = [];
valdata = [];
valclass = [];

data_class = 0;
for i = full_data
    random_i = randperm(100);
    for j = random_i(1:80)
        % Data interpolation so that data can be flattened for storing data
        % in 2D matrix
        d = i{1}{j}{1};
        dd = interp_digit_c(d,interp_p,'spline');
        traindata(end+1,:) = dd(:);
        trainclass(end+1) = data_class;
    end
    for j = random_i(80+1:end)
        d = i{1}{j}{1};
        dd = interp_digit_c(d,interp_p,'spline');
        valdata(end+1,:) = dd(:);
        valclass(end+1) = data_class;
    end
    data_class = data_class+1;
end
trainclass = trainclass';
valclass = valclass';

dims = size(traindata,2);

fdr_scores = zeros(1,dims-1);
for i = 2:dims
    fdr_scores(i-1) = fdr(traindata(:,1:i), trainclass);
end

visualize_fdr(fdr_scores)

function score = fdr(traindata,trainclass)
% Fisher discriminant ratio
% Inputs:
% traindata     Training data
% trainclass    Training data class labels

y = unique(trainclass);
mu_data = [];
cov_data = {};
for i = 1:length(y)
    y_i = find(trainclass==i-1);
    cov_data{end+1} = cov(traindata(y_i,:));
    mu_data(i,:) = mean(traindata(y_i,:),1);
end

pairs = zeros(length(y),length(y));
for i = 1:length(y)
    for j = 1:length(y)
        if i ~=j
            pairs(i,j) = (mu_data(i,:)-mu_data(j,:))*((cov_data{i}+cov_data{j})\(mu_data(i,:)-mu_data(j,:))');
        end
    end
end
score = sum(pairs,'all');
end

function visualize_fdr(fdr_scores)
figure()
hold on
plot(fdr_scores)
plot(diff(fdr_scores))
xlabel('Number of features used')
ylabel('FDR value / change')
legend('FDR score', 'diff(FDR score)')
grid on
end
