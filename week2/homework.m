clearvars 
close all
clc

% Sample standard deviation

A = [1 2 3 4 8; 4 1 5 3 8]';

sample_standard_deviation(A)

function[v] = sample_standard_deviation(A)
[col, row] = size(A);

% number of observations
n = zeros([1, row]);

% mean
m = zeros([1, row]);

for j = 1:row
    for i = 1:col
        n(j) = n(j)+1;
        m(j) = m(j)+A(i,j);
    end
end

m = m./n;

% variance
v = zeros([1, row]);

for j = 1:row
    for i = 1:col
        v(j) = v(j) + (A(i,j)-m(j))^2;
    end
end

v = v./(n-1);
end
