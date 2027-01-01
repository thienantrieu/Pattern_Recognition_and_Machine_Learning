clearvars
close all
clc

% Feature 1

f1_mean1 = 1;
f1_mean2 = 8;

f1_std1 = 1.5;
f1_std2 = 3.4;

% Feature 2

f2_mean1 = 5;
f2_mean2 = 8;

f2_std1 = 1.33;
f2_std2 = 0.58;

FDR_1 = (f1_mean1-f1_mean2)^2/(f1_std1^2+f1_std2^2)
