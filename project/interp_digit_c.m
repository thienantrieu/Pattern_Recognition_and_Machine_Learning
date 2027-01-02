function dd = interp_digit_c(d,interp_p,method)
% https://se.mathworks.com/matlabcentral/answers/21849-how-to-generate-a-3d-spline-curve-can-interp3-be-of-help
% Interpolation based on the distance between the points
% Inputs:
% d             Data
% interp_p      Interpolation points
% method        Interpolation method

% Outputs:
% dd            Interpolated data

% If data consist missing values
d = rmmissing(d);

CS = [0;cumsum(sqrt(sum(diff(d,[],1).^2,2)))];

% Deletes possible stopping points as it crashes the interpolation
[CS, iCS] = unique(CS);
d  = d(iCS,:);
dd = interp1(CS, d, linspace(0,CS(end),interp_p),method);
end
