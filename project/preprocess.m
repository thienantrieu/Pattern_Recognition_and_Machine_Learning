clearvars 
close all
clc

% Script to check for nan and duplicate values in data and also to
% calculate different statistics for length of data (min, max,median and mean)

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
fprintf('Mean length %d \n',interp_p)
fprintf('Minimum length %d \n',min(lengths))
fprintf('Median length %d \n',median(lengths))
fprintf('Maximum length %d \n',max(lengths))

data = [];
dataclass = [];
duplicates = 0;
nans = 0;

data_class = 0;
for i = full_data
    for j = 1:100
        d = i{1}{j}{1};
        dd = interp_digit_c(d,interp_p,'spline');
        data(end+1,:) = dd(:);
        dataclass(end+1) = data_class;

        duplicates = duplicates + double(any(all(diff(d)==0,2)));
        nans = nans + double(any(isnan(d)));
    end
    data_class = data_class+1;
end
duplicates
nans

