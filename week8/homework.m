clearvars
close all
clc

% Question 1

mu1 = [-1; 1];
mu2 = [3; -1];

sig2 = 2;

P1 = 9/10;
P2 = 1/10;

S = sig2*eye(2,2);

% case 1 equal covariance
x01 = 1/2*(mu1+mu2)-log(P1/P2)*(mu1-mu2)/sqrt((mu1-mu2)'*inv(S)*(mu1-mu2))^2

% case 2 equal variance and no covariance
x02 = 1/2*(mu1+mu2)-sig2*log(P1/P2)*(mu1-mu2)/norm(mu1-mu2)^2

% Question 2
load("t102.mat")

round([mean(X),var(X)],2)

round([1, 1/(length(X))*sum((X-1).^2)],2)

