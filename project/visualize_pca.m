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

dims = 20;

[pca_data,~,pca_components,Ds] = pca_digit(traindata, valdata, dims);

corr_data = corrcoef(traindata);

nexttile()
h = heatmap(corr_data);
h.Title = 'Correlation matrix (traindata)';
h.ColorLimits = [-1 1];
h.GridVisible = 'off';
title('Correlation matrix')

nexttile()
plot(1:length(diag(Ds)), diag(Ds)/sum(Ds,'all'))
title('Scree plot')
grid on

nexttile()
plot(1:length(diag(Ds)), cumsum(diag(Ds)/sum(Ds,'all')))
title('Cumulative eigenvalues')
grid on

figure()
for i = 1:2:size(pca_data,2)
    nexttile()
    biplot(pca_components(:,i:i+1),'Scores',pca_data(:,i:i+1))
    xlabel(sprintf('Component %d',i))
    ylabel(sprintf('Component %d',i+1))
    grid on
end
