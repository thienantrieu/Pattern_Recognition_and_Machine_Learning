clearvars 
close all
clc

load("t030.mat")

C = 1000;
testclass = svm_nonlinear(X,y,X,C)

function testclass = svm_nonlinear(traindata, trainclass, testdata, C)
% Non-linear support vector machine
% The type of kernel is determined by function kernel_poly2(x, y)

% Initialisation
X = traindata;
y = trainclass';
y(y == 2) = -1; % recoding the second class

N = size(X, 2)

% Optimisation arguments for quadprog
tol = 1e-3;
kernel = kernel_poly2(X,X);

H = y*y'.*kernel; % for function to optimise
H = (H+H')/2;
f = -ones(N,1); % for function to optimise
A = []; % constraints
b = []; % constraints
Aeq = y'; % constraints
beq = 0; % constraints
LB = zeros(N,1); % lower bound for x
UB = C*ones(N,1); % upper bound for x


% Minimisation of 1/2*x'*H*x + f'*x by quadratic programming
lambda = quadprog(H, f, A, b, Aeq, beq, LB, UB);

% Support vectors based on close-to-zero lambda values
k = find(lambda>=tol & C-tol>=lambda & y==1,1);

% Classification of the test data
k1 = kernel_poly2(X,testdata);
k2 = kernel_poly2(X,X(:,k));

d_fun = 1+sum(lambda.*y.*k1-lambda.*y.*k2);

testclass = (2 - (d_fun>0))';

% Class 1
sum(lambda>tol & y==1)

% Class 2
sum(lambda>tol & y==-1)
end
%% Kernel function
function r = kernel_poly2(x1, x2)
% r = kernel_poly2(x1,x2)
%
% Inhomogeneous second-order polynomial kernel function
r = (x1' * x2 + 1).^2;
end