clearvars 
close all
clc

% Script for visualizing the data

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

for i = 1:10
    figure()
    data = full_data{i}{1}{1};
    plot3(data(:,1),data(:,2),data(:,3))
    grid on
    title(num2str(i-1))
    view(3)
end

dd = interp_digit_c(full_data{1}{1}{1},interp_p,'spline');
figure()
plot3(dd(:,1),dd(:,2),dd(:,3))
grid on
title('Interpolated 0')
view(3)
