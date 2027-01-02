function dd = interp_digit_t(d,interp_p)
% https://se.mathworks.com/matlabcentral/answers/473087-how-do-you-calculate-a-trajectory-through-a-series-of-3d-points-using-cubic-splines
% Time-based interpolation
% Inputs:
% d             Data
% interp_p      Interpolation points

% Outputs:
% dd            Interpolated data

% If data consist missing values
d = rmmissing(d);

t = 1:size(d(:,1),1);
tt = linspace(t(1),t(end),interp_p);
xx = interp1(t,d(:,1),tt,'spline')';
yy = interp1(t,d(:,2),tt,'spline')';
zz = interp1(t,d(:,3),tt,'spline')';
dd = [xx, yy, zz];
end
