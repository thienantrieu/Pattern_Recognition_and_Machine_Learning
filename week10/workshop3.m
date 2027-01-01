%% Initialisation
clearvars
close all
clc

rng('default'); % if reproducibility of results is needed

% Data onboarding for loading, understanding, transforming and splitting for supervised learning
load("humanactivity.mat")

[nObs, nFeat] = size(feat)

feat_range = max(feat,[],1)- min(feat,[],1);
fprintf('Minimal value of range of feature is %f \n',min(feat_range))
fprintf('Maximal value of range of feature is %f \n',max(feat_range))

class_balance = zeros(size(unique(actid)));
for i = unique(actid)'
    class_balance(i) = sum(actid==i);
end

nClasses = length(unique(actid));

fprintf('Number of classes: %d \n', nClasses)
class_balance

random_i = randperm(length(actid));

% Split test 10% validation 10% and training 80% 
% medium sized data 10 000-100 000 samples
n = round(length(actid)*0.9);

% Split the data 
traindata = feat(random_i(1:n),:);
trainclass = actid(random_i(1:round(n)));

testdata = feat(random_i(n+1:end),:);
testclass = actid(random_i(n+1:end));

% Transform the data set so that it is suitable for training a neural network
% Optional: Data normalisation
% Mean variance
normalised_train = zeros(size(traindata));
normalised_test = zeros(size(testdata));

for i = 1:nFeat
    normalised_train(:,i) = (traindata(:,i) - mean(traindata(:,i))) / std(traindata(:,i));
    normalised_test(:,i) = (testdata(:,i) - mean(traindata(:,i))) / std(traindata(:,i));
end

testdata = normalised_test;

% one-hot
hotclass = zeros(length(trainclass),nClasses);
for i = 1:nClasses
    hotclass(:,i) = trainclass == i;
end

% Neural network architecture
% Design a neural network for solving the classification task 

% Optional: follow the Occam's razor principle

% Model training
% Train the selected model using the training data

% 10/80 split validation and training data from the original data
[train_obs,~] = size(normalised_train);

traindata = normalised_train(1:round(train_obs*8/9),:);
trainclass = hotclass(1:round(train_obs*8/9),:);

valdata = normalised_train(round(train_obs*8/9)+1:end,:);
valclass = hotclass(round(train_obs*8/9)+1:end,:);

% Optional: optimise the model's hyperparameters with appropriate data
% Using sequential search with fixed parameters
lr = 0.45;
epochs = 500;
nWeights = 10;

[a,d,nWeights,epochs,lr] = hp_tuning(traindata, trainclass, valdata, valclass, lr,epochs,nWeights);

layers = [ featureInputLayer(nFeat), fullyConnectedLayer(nWeights), reluLayer, fullyConnectedLayer(nClasses),softmaxLayer];

info = analyzeNetwork(layers)
figure()
plot(layerGraph(layers))

% Plotting final training and validation loss and accuracy curves with
% optimized parameters
[w1, b1, w2, b2,results] = trainNN(traindata, trainclass, nWeights, a,d, lr, epochs,valdata,valclass);

figure()
nexttile()
hold on
plot(results(:,1))
plot(results(:,2)) 
set(gca,'YScale','log')
legend('train','validation')
xlabel('epochs')
ylabel('cross-entropy loss') 
grid on

nexttile()
hold on
plot(results(:,3))
plot(results(:,4))
legend('train','validation')
xlabel('epochs')
ylabel('accuracy')
grid on

% Model testing
% Classify the test set samples by applying the trained/optimised model
h_test = a(testdata*w1+b1);
o_test = soft_max(h_test*w2+b2);

% test accuracy
[~,pred] = max(o_test,[],2);

accuracy = mean(pred==testclass)

% Analyse the experimental results
% Confusion matrix
M = zeros([nClasses,nClasses]);

for i = 1:nClasses
    for j = 1:nClasses
        M(i,j) = sum((pred==j) & (testclass==i));
    end
end

% class-wise accuracy
cw_accuracy = diag(M)./sum(M,2)

precision = diag(M)./sum(M,1)'

figure()
h = heatmap(string(actnames),string(actnames),M,XLabel='Predicted', YLabel='True');
title('Confusion matrix of neural network')

function[w1, b1, w2, b2,results] = trainNN(traindata, trainclass, nWeights,a,da, lr, epochs,valdata,valclass)
rng('default')
[m,nFeat] = size(traindata);
[~,nClasses] = size(trainclass);

% Uniformly distributed numbers in [-0.5,0.5]
% Hidden layer
w1 = -0.5+rand([nFeat,nWeights]);
b1 = -0.5+rand([1,nWeights]);

% Outer layer
w2 = -0.5+rand([nWeights,nClasses]);
b2 = -0.5+rand([1,nClasses]);

results = zeros(epochs,4);

for i = 1:epochs
    % Forward pass
    % input to hidden
    h_pre = traindata * w1 + b1;
    h = a(h_pre);

    % hidden to output
    o_pre = h*w2 + b2;
    o = soft_max(o_pre);

    % Backpropagation
    % derivatives
    dz2 = o-trainclass;
    dw2 = (1/m)*h'*dz2;
    db2 = (1/m)*sum(dz2,1);
    
    dz1 = (dz2*w2').*da(h_pre);
    dw1 = (1/m)*traindata'*dz1;
    db1 = (1/m)*sum(dz1,1);
    
    % update
    w2 = w2-lr*dw2;
    b2 = b2-lr*db2;
    w1 = w1-lr*dw1;
    b1 = b1-lr*db1;

    % Cross-entropy loss for training data
    % +eps for stability log(0) = -Inf
    results(i,1) = -mean(sum(trainclass.*log(o+eps),2));

    % training accuracy
    [~,p] = max(o,[],2);
    [~,tt] = max(trainclass,[],2);
    results(i,3) = mean(p==tt);

    % Validation data with only forward pass
    % input to hidden
    h_pre = valdata * w1 + b1;
    h = a(h_pre);

    % hidden to output
    o_pre = h*w2 + b2;
    o = soft_max(o_pre);

    % Cross-entropy loss for validation data
    % +eps for stability log(0) = -Inf
    results(i,2) = -mean(sum(valclass.*log(o+eps),2));

    % validation accuracy
    [~,p] = max(o,[],2);
    [~,tv] = max(valclass,[],2);
    results(i,4) = mean(p==tv);
end

end

function y = soft_max(x)
    x = x-max(x,[],2);
    e = exp(x);
    y = e./sum(e,2);
end


function[a,d,nWeights,epochs,lr] = hp_tuning(traindata,trainclass,valdata,valclass, lr,epochs,nWeights)
% Activation function 1 (step function)
a1 = @(x) x>=0;
d1 = @(x) dirac(x);

% Activation function 2 (ReLU function)
a2 = @(x) max(0,x);
d2 = @(x) x>0;

% Activation function 3 (Swish function)
a3 = @(x) x.*(1./(1+exp(-1.*x)));
d3 = @(x) (x+sinh(x)) ./ (4*cosh(x./2).^2)+1/2;

% Activation function 5 (Tanh function)
a4 = @(x) tanh(x);
d4 = @(x) 1-tanh(x).^2;

% Activation function 6 (Sigmoid function)
a5 = @(x) 1./(1+exp(-x));
d5 = @(x) 1./(1+exp(-x)).*(1-1./(1+exp(-x)));

t1 = tiledlayout();
[~, ~, ~, ~,results] = trainNN(traindata, trainclass, nWeights,a1,d1, lr, epochs,valdata,valclass);
nexttile()
hold on
plot(results(:,1),'r*')
plot(results(:,2),'b--')
plot(results(:,3),'ksquare')
plot(results(:,4),'g--')
xlabel('epochs')
title('step function')
grid on
fprintf('Validation accuracy for step function: %f \n',results(end,4))

nexttile()
hold on
[~, ~, ~, ~,results] = trainNN(traindata, trainclass, nWeights,a2,d2, lr, epochs,valdata,valclass);
plot(results(:,1),'r*')
plot(results(:,2),'b--')
plot(results(:,3),'ksquare')
plot(results(:,4),'g--')
title('ReLU')
xlabel('epochs')
grid on
fprintf('Validation accuracy for ReLU: %f \n',results(end,4))

[~, ~, ~, ~,results] = trainNN(traindata, trainclass, nWeights,a3,d3, lr, epochs,valdata,valclass);
nexttile()
hold on
plot(results(:,1),'r*')
plot(results(:,2),'b--')
plot(results(:,3),'ksquare')
plot(results(:,4),'g--')
title('Swish')
xlabel('epochs')
grid on
fprintf('Validation accuracy for swish: %f \n',results(end,4))

[~, ~, ~, ~,results] = trainNN(traindata, trainclass, nWeights,a4,d4, lr, epochs,valdata,valclass);
nexttile()
hold on
plot(results(:,1),'r*')
plot(results(:,2),'b--')
plot(results(:,3),'ksquare')
plot(results(:,4),'g--')
title('Tanh')
xlabel('epochs')
grid on
fprintf('Validation accuracy for tanh: %f \n',results(end,4))

[~, ~, ~, ~,results] = trainNN(traindata, trainclass, nWeights,a5,d5, lr, epochs,valdata,valclass);
nexttile()
hold on
plot(results(:,1),'r*')
plot(results(:,2),'b--')
plot(results(:,3),'ksquare')
plot(results(:,4),'g--')
title('Sigmoid')
xlabel('epochs')
grid on

fprintf('Validation accuracy for sigmoid: %f \n',results(end,4))
lgd = legend('cross-entropy loss train', 'cross-entropy loss validation', 'training accuracy','validation accuracy');
lgd.Layout.Tile = 6;
title(t1,'Optimising the activation function')

% By Occam's razor choosing ReLU
a = a2;
d = d2;

% Optimizing number of weights
val_weights = zeros([11,1]);
for i = 1:11
    [~, ~, ~, ~,results] = trainNN(traindata, trainclass, i,a,d, lr, epochs,valdata,valclass);
    val_weights(i) = results(end,4);
end
val_weights
[~,nWeights] = max(val_weights,[],1);
% Small differences in validation accuracy after 5 weights

% Optimizing epochs
figure()
hold on
[~, ~, ~, ~,results] = trainNN(traindata, trainclass, nWeights, a,d, lr, 3000,valdata,valclass);
plot(results(:,4))
plot(results(:,2))
ylabel('Accuracy')
xlabel('epochs')
legend('Validation accuracy','Validation loss')
title('Optimizing epochs')
grid on

[~,epochs] = max(results(:,4));
% No significant overfitting

% Studying the learning rate stability
figure()
for i = 0.2:0.05:0.9
    [~, ~, ~, ~,results] = trainNN(traindata, trainclass, nWeights, a,d, i, epochs,valdata,valclass);
    nexttile()
    hold on
    plot(results(:,2))
    ax = gca;
    ax.YScale = 'log';
    title(num2str(i))
    ylabel('Cross-entropy loss')
    xlabel('epochs')
    grid on
    fprintf('Learning rate: %0.2f, validation accuracy: %f \n',i,results(end,4))
end

% Chosen from the search: smooth validation loss with no spikes up to the optimized epochs.
% 0.5 shows small jitter late in validation loss, and 0.55 and 0.6 show cross-entropy loss spikes.
% 0.45 keeps a margin from the stability limit at a similar final accuracy.
lr = 0.45;
end