function [W_train, W_val] = non_nmf(traindata,valdata,p)
% Non-negative matrix factorization
% Inputs:
% traindata         Training data
% valdata           Validation/test data
% p                 Reducing to p dimensions

% Outputs:
% W_train           W matrix for training data
% W_val             W matrix for validation/test data

% V ~= W*H
% m*n ~= (m*p)*(p*n)
% W basis
% H components

rng('default')

% https://en.wikipedia.org/wiki/Non-negative_matrix_factorization

% Lee, D. and Seung, H.S., 2000. Algorithms for non-negative matrix factorization. 
% Advances in neural information processing systems, 13.

% Min-max scaling so V is non-negative
V_train = (traindata - min(traindata,[],1))./(max(traindata,[],1)-min(traindata,[],1)+eps);

% To stop values being negative if they are outside min-max of training
% array
V_val = max((valdata - min(traindata,[],1))./(max(traindata,[],1)-min(traindata,[],1)+eps),0);

[m_train,n_train] = size(V_train);
[m_val,~] = size(V_val);

% Random starting values in matrices W and H
W_train = rand(m_train,p); 
H_train = rand(p,n_train);
W_val = rand(m_val,p); 

% The Lee-Seung multiplicative update algorithm
for i = 1:1000                         
    H_train = H_train.*(W_train'*V_train)./(W_train'*(W_train*H_train)+eps);
    W_train = W_train.*(V_train*H_train')./(W_train*(H_train*H_train')+eps);
end
for i = 1:1000
    % No data leakage
    W_val = W_val.*(V_val*H_train')./(W_val*(H_train*H_train')+eps);
end
end