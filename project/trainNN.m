function[w1, b1, w2, b2,results] = trainNN(traindata, trainclass, nWeights,a,da, lr, epochs,valdata,valclass)
% Neural network classifier
% Inputs:
% traindata     Training data
% trainclass    Training data class labels
% nWeights      Size of hidden layer
% a             Activation function
% da            Derivative of activation function
% lr            Learning rate
% epochs        Number of passes/epochs
% valdata       Validation data
% valclass      Validation data class labels

% Outputs:
% w1            Hidden layer weight
% b1            Hidden layer bias
% w2            Output layer weight
% b2            Output layer bias

rng('default')

[m,nFeat] = size(traindata);
[~,nClasses] = size(trainclass);

% Uniformly distributed numbers in [-0.5,0.5]
% Hidden layer
w1 = -0.5+rand([nFeat,nWeights]);
b1 = -0.5+rand([1,nWeights]);

% Output layer
w2 = -0.5+rand([nWeights,nClasses]);
b2 = -0.5+rand([1,nClasses]);

results = zeros(epochs,4);

for i = 1:epochs
    % Forward pass
    % Input to hidden
    h_pre = traindata * w1 + b1;
    h = a(h_pre);

    % Hidden to output
    o_pre = h*w2 + b2;
    o = soft_max(o_pre);

    % Backpropagation
    % Derivatives
    dz2 = o-trainclass;
    dw2 = (1/m)*h'*dz2;
    db2 = (1/m)*sum(dz2,1);

    dz1 = (dz2*w2').*da(h_pre);
    dw1 = (1/m)*traindata'*dz1;
    db1 = (1/m)*sum(dz1,1);

    % Update
    w2 = w2-lr*dw2;
    b2 = b2-lr*db2;
    w1 = w1-lr*dw1;
    b1 = b1-lr*db1;

    % Cross-entropy loss for training data
    % +eps for stability log(0) = -Inf
    results(i,1) = -mean(sum(trainclass.*log(o+eps),2));

    % Training accuracy
    [~,p] = max(o,[],2);
    [~,tt] = max(trainclass,[],2);
    results(i,3) = mean(p==tt);

    % Validation data with only forward pass
    % Input to hidden
    h_pre = valdata * w1 + b1;
    h = a(h_pre);

    % Hidden to output
    o_pre = h*w2 + b2;
    o = soft_max(o_pre);

    % Cross-entropy loss for validation data
    % +eps for stability log(0) = -Inf
    results(i,2) = -mean(sum(valclass.*log(o+eps),2));

    % Validation accuracy
    [~,p] = max(o,[],2);
    [~,tv] = max(valclass,[],2);
    results(i,4) = mean(p==tv);
end

end

function y = soft_max(x)
% Softmax activation function in output layer

x = x-max(x,[],2);
e = exp(x);
y = e./sum(e,2);
end
