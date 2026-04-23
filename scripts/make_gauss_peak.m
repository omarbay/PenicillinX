function g = make_gauss_peak(N, center, width, scale)
    % Unit-normalized Gaussian peak, matching the inner-loop construction
    % in IndPenSim_V2.01/Raman_Sim.m
    g = zeros(N, 1);
    std_dev = width / 2;
    for x = -width*2 : width*2
        idx = x + center;
        if idx >= 1 && idx <= N
            g(idx) = (std_dev*sqrt(2*pi))^-1 * exp(-0.5*((x/std_dev)^2)) * scale;
        end
    end
end
