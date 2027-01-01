clearvars
close all
clc

load("x.mat")
train_x = x;

load('test_x.mat')
test_x = x;

k = [5, 10, 20, 40];

N = length(train_x);

mu = mean(train_x);
sigma = sqrt(mean((train_x-mu).^2));
q = normpdf(test_x,mu,sigma);

V = @(r,d) (r^d*pi^(d/2))/gamma(d/2+1);

kl = [];

for i = k
    p = zeros(size(test_x));
    for j = 1:length(test_x)
        distances = sort(sqrt((test_x(j)-train_x).^2));
        p(j) = i/(N*V(distances(i),1));
    end
    kl(end+1) = sum(p.*log(p./q));
end

[~,idx] = min(kl);
knn = zeros(size(test_x));

for i = 1:length(test_x)
    distances = sort(sqrt((test_x(i)-train_x).^2));
    knn(i) = k(idx) / (N*V(distances(k(idx)),1));
end

% Silverman rule for h
h = (4*sigma^5/(3*N))^(1/5);
kde = zeros(size(test_x));

for i = 1:length(test_x)
    kde(i) = 1/h*(1/N*sum(normpdf((test_x(i)-train_x)/h)));
end

hold on
histogram(train_x,'Normalization','pdf')

plot(test_x, q, 'r-', 'LineWidth', 2);
plot(test_x,knn, 'b-', 'LineWidth', 2);
plot(test_x,kde, 'k-', 'LineWidth', 2);
legend('Train histogram','Normal (MLE)','KNN','KDE')
xlabel('x'); 
ylabel('Probability density'); 
grid on