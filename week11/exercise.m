clearvars
close all
clc

rng('default')

load('gmmdata.mat')

data = gmmdata;
n = 1;
for  J = 1:6
    [mu, Sigma, P] = em_gmm(data, J,n);
    n = n+1;
end

function [mu, Sigma, P] = em_gmm(data, J, iter,epsilon)
%EM_GMM Gaussian mixture modelling by using expectation maximisation
%
% Output:
%   mu - means of the mixture components.
%   Sigma - covariances of the mixture components.
%   P - probabilities (mixing parameters) of the mixture components.
% Input:
%   data - dataset to be modelled.
%   J - number of the mixture components.
%   epsilon - difference threshold for continuing iteration

% Initialisation
[l, N] = size(data); % dimensionality and number of samples
if ~exist('epsilon', 'var')
    epsilon = 0.001;
end

mu = zeros(l, J); % mixture component means
Sigma = zeros(l, l, J); % mixture component covariances
P = repmat(1/J, J, 1); % mixture component probabilities (mixing parameter)

% Initialize the mixture components with mean and covariance
indices = randperm(N,J);
for i = 1:J
    mu(:,i) = data(:,indices(i));
    Sigma(:,:,i) = cov(data');
end
iterInd = 1;

% Start visualising the data
visualise_data(J, mu, Sigma, data,iter)

% Estimate the mixture parameters
while true % iterate forever (till the end criterion is met)
    % Pre-allocate the next values
    newmu = zeros(l, J);
    newP = zeros(J, 1);
    newSigma = zeros(l, l, J);

    for j = 1:J % for all mixture components
        % Update the mean
        r = pjxk(j, data,mu, Sigma, P,J);
        Nj = sum(r);
        newmu(:, j) = (data*r') / Nj;

        % Update the covariance
        d = data-newmu(:,j);
        newSigma(:, :, j) = (d.*r)*d'/Nj;

        % Update the probability in the mixture
        newP(j) = Nj/N;
    end

    % Are the means moving: is it time to end the iteration?
    if norm(mu - newmu) < 0.01
        break
    end

    % Update the variables for the next iteration
    mu = newmu;
    Sigma = newSigma;
    P = newP;
    iterInd = iterInd + 1;

    % Update the visualisation
    visualise_data(J, mu, Sigma, data,iter)
    drawnow limitrate
end
% Visualise the final result
visualise_data(J, mu, Sigma, data,iter)
end

% Helper function for determining P(j|\mathbf{x}_k; \Theta(t))
function r = pjxk(j, xk, mu, Sigma, P, J)
num = pxk(xk, mu(:,j),Sigma(:,:,j))*P(j);
den = zeros(1,size(xk,2));

for i = 1:J
    den = den + pxk(xk,mu(:,i),Sigma(:,:,i))*P(i);
end
r = num./den;
end

% Helper function for determining p(\mathbf{x}_k; \Theta(t))
function q = pxk(xk, muj, Sigmaj)
p = size(xk,1);
d = xk-muj;

q = (1/(2*pi))^(p/2)*det(Sigmaj)^(-1/2)*exp(-1/2 * sum(d .* (Sigmaj\d), 1));

% Much slower
% q = (1/(2*pi))^(p/2)*det(Sigmaj)^(-1/2)*exp(-1/2 * diag(d' * inv(Sigmaj) * d)');
end

% For visualisation also while iterating
function visualise_data(J, mu, Sigma, data,iter)
figure(iter);
clf;
scatter(data(1, :), data(2, :), 1);
hold on;
axis equal;
for i = 1:J
    plot_gaussian_ellipsoid(mu(:, i), Sigma(:, :, i));
end
hold off;
end

function plot_gaussian_ellipsoid(mu, Sigma)
[vecs, vals] = eig(Sigma);
[vals, order] = sort(diag(vals));
vecs = vecs(:, order);
theta = atan2(vecs(2,1), vecs(1,1));
r = 2 * sqrt(vals);

t = linspace(0, 2*pi, 100);
circle = r .* [cos(t); sin(t)];
coords = mu + [cos(theta), -sin(theta); sin(theta), cos(theta)] * circle;
plot(coords(1,:), coords(2,:));
end