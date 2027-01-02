function [traindata,valdata,pca_components,Ds] = pca_digit(traindata, valdata, d)
% Principal Component Analysis/Discrete Karhunen-Loéve transform
% Inputs:
% traindata         Training data
% valdata           Validation/test data
% d                 PCA reduces to d dimensions

% Outputs:
% traindata         Training data (Reduced dimensions)
% valdata           Validation/test data (Reduced dimensions)
% pca_components    PCA components
% Ds                Eigenvalues sorted biggest to smallest

% https://youtu.be/fkf4IBRSeEc?si=M3esZV46twGiGD6Y
% Covariance 
cov_data = cov(traindata);

% Eigenvectors and eigenvalues
[V, D] = eig(cov_data);
[~,ind] = sort(diag(D),'descend');
Ds = D(ind,ind);

% Loadings Vs
Vs = V(:,ind);
pca_components = Vs(:,1:d);

mu = mean(traindata);

traindata = (traindata-mu)*pca_components;
valdata = (valdata-mu)*pca_components;
end
