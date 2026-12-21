function y = smooth(x, span)
    % Octave replacement for MATLAB's smooth(x, span) (Curve Fitting Toolbox).
    % Default 'moving' method with shrinking-window at endpoints:
    %   - span must be odd; if even, subtract 1
    %   - endpoint i uses window size min(2*i+1, span) centered at i,
    %     but never extending past the array boundaries.
    if nargin < 2
        span = 5;
    end
    if mod(span, 2) == 0
        span = span - 1;
    end
    n = length(x);
    half = (span - 1) / 2;
    y = zeros(size(x));
    for i = 1:n
        hw = min([i-1, n-i, half]);
        y(i) = mean(x(i-hw : i+hw));
    end
end
