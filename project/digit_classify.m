function preds = digit_classify(testdata)
% Loading data
M = load("model.mat");

traindata = M.data;
trainclass = M.dataclass;
interp_p = M.interp_p;

% Li, Y. (2010, April). Protractor: a fast and accurate gesture recognizer. 
% In Proceedings of the SIGCHI conference on Human Factors in computing systems (pp. 2169-2172).

% Interpolate testdata so that distances can be calculated for every point
% despite of different data sizes

testdata = interp_digit(testdata,interp_p);
testdata = testdata(:)';

% K-Nearest Neighbor k = 1

% Pearson correlation coefficient
n = numel(testdata);
exy = sum(testdata.*traindata, 2) / n;
ex = sum(testdata) / n;
ey = sum(traindata, 2) / n;     
ex2 = sum(testdata.^2) / n;    
ey2 = sum(traindata.^2, 2) / n; 

% Safeguarding for negative values in square root and zero division
rho = ((exy - ex.*ey) ./ (sqrt(max(ex2 - ex.^2,0)+eps) .* sqrt(ey2 - ey.^2)));

% Measuring the distances by the distance correlation
% same as pdist2(testdata,traindata,'correlation') 1-rho
distances = 1 - rho';

% Determining the index of the smallest distance
[~, idx] = min(distances);

% Finding the corresponding label with the same index in training data  
preds = trainclass(idx);
end

function dd = interp_digit(d,interp_p)
% https://se.mathworks.com/matlabcentral/answers/21849-how-to-generate-a-3d-spline-curve-can-interp3-be-of-help
% Interpolation based on the distance between the points

% If data consist missing values
d = rmmissing(d);

CS = [0;cumsum(sqrt(sum(diff(d,[],1).^2,2)))];

% Deletes possible stopping points as it crashes the interpolation
[CS, iCS] = unique(CS);
d  = d(iCS,:);
dd = interp1(CS, d, linspace(0,CS(end),interp_p),'spline');
end
