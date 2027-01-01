clearvars
close all
clc

load("t103.mat")

class_recode = zeros(size(class'));
for i = 1:length(class_recode)
    if class(i)==2
        class_recode(i) = -1;
    else
        class_recode(i) = 1;
    end
end

[w,w0] = svm(data,class_recode); 

function[w, w0] = svm(x,y)
tol = 1e-5;
C = 1000;
N = size(x,2);
H = y*y'.*(x'*x);
f = -ones(N,1);

Aeq = y'; 
beq = 0;

LB = zeros(N, 1); 
UB = C * ones(N, 1);

A = [ ]; 
b = [ ];

lambda = quadprog(H, f, A, b, Aeq, beq, LB, UB);
k = find(lambda>tol & C-tol>lambda & y==1,1);

w = sum(lambda.*y.*x');
w0 = 1-x(:,k)'*w';

fprintf("Support vectors, class +1: %d\n", sum(lambda > tol & y == 1))
fprintf("Support vectors, class -1: %d\n", sum(lambda > tol & y == -1))
end
