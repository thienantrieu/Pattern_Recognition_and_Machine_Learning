clearvars
close all
clc

mean1 = [-8; -5];
mean2 = [6; 0];

cov1 = [0.6, 0; 0, 0.3];
cov2 = [0.3, 0; 0, 0.7];

FDR_1 = (mean1(1)-mean2(1))^2/(cov1(1)+cov2(1));
FDR_2 = (mean1(end)-mean2(end))^2/(cov1(end)+cov2(end));

FDR_n = (mean1-mean2)'*inv(cov1+cov2)*(mean1-mean2);

fprintf('FDR_1: %0.2f \n',round(FDR_1,2))
fprintf('FDR_2: %0.2f \n',round(FDR_2,2))
fprintf('FDR_n: %0.2f \n',round(FDR_n,2))

x1 = [-8; -1];
x2 = [3; -3];
x3 = [8; -2];
x4 = [-5; -9];
x5 = [-1; 1];

X = [x1,x2,x3,x4,x5];

% Min-max normalization
[row,col] = size(X);

for i = 1:row
    x_min = min(X(i,:));
    x_max = max(X(i,:));
    for j = 1:col
        mm = (X(i,j)-x_min)/(x_max-x_min);
        fprintf('Min-max normalization feature %0.0f result %0.0f: %0.2f \n', [i,j,round(mm,2)])
    end
end

fprintf('\n')

MV = zeros(size(X));

% Mean-variance normalization
for i = 1:row
    x_avg = mean(X(i,:));
    x_std = std(X(i,:));
    for j = 1:col
        mv = (X(i,j)-x_avg)/x_std;
        MV(i,j) = mv;
        fprintf('Mean-variance normalization feature %0.0f result %0.0f: %0.2f \n', [i,j,round(mv,2)])
    end
end

fprintf('\n')

% Softmax-scaling

for i = 1:row
    for j = 1:col
        sm = 1/(1+exp(-MV(i,j)));
        fprintf('Softmax-scaling feature %0.0f result %0.0f: %0.2f \n', [i,j,round(sm,2)])
    end
end

