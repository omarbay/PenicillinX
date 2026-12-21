% Generates three .mat fixtures consumed by the red/green tests.
% Usage:  cd "Python conversion";  octave scripts/octave_generate_fixtures.m
%
% Run after scripts/octave_smoke_test.m has passed.
pkg load signal

addpath('scripts');
addpath('../IndPenSim_V2.01');
mkdir('tests/fixtures');

% ==========================================================
% Fixture A:  smooth(x, 25) on a deterministic random-walk
% -- gold for the shrinking-window boundary test (cycle 5)
% ==========================================================
rand('state', 42);
steps = sign(rand(2200,1) - 0.5) * 50;
steps(rand(2200,1) < 1/3) = 0;
walk = cumsum(steps);
smoothed = matlab_smooth(walk, 25);
save('-v7', 'tests/fixtures/smooth_fixture.mat', 'walk', 'smoothed');

% ==========================================================
% Fixture B:  sgolayfilt(sin_wave, 2, 5) + diff
% -- gold for cycles 6 (savgol_diff)
% ==========================================================
n = 2200;
synthetic = sin(linspace(0, 20*pi, n))' + 0.3 * cos(linspace(0, 100*pi, n))';
sg_filtered = sgolayfilt(synthetic, 2, 5);
sg_diff = diff(sg_filtered);
save('-v7', 'tests/fixtures/savgol_fixture.mat', 'synthetic', 'sg_filtered', 'sg_diff');

% ==========================================================
% Fixture C:  noise-free Raman spectra at 4 synthetic states
% -- gold for cycle 4 (raman_step noise-free)
% -- Runs a modified Raman_Sim with noise zeroed.
% ==========================================================
% States at "k=50, 200, 500, 1000" with physically plausible values
states(1) = struct('P', 0.2, 'X', 5.0,  'Viscosity', 10.0, 'S', 5.0,  'PAA', 1500.0);
states(2) = struct('P', 5.0, 'X', 30.0, 'Viscosity', 50.0, 'S', 0.5,  'PAA', 1200.0);
states(3) = struct('P', 20.0, 'X', 40.0, 'Viscosity', 100.0, 'S', 0.1,  'PAA', 800.0);
states(4) = struct('P', 30.0, 'X', 35.0, 'Viscosity', 200.0, 'S', 0.05, 'PAA', 400.0);
k_values = [50, 200, 500, 1000];
h_val = 0.2; T_val = 230.0;

Wavenumber_max = 2200;
reference_Spectra_2200 = load('reference_Specra.txt');
reference_spectra = reference_Spectra_2200(1:Wavenumber_max, 2);

for idx = 1:4
    st = states(idx); k = k_values(idx);

    % Baseline
    Intensity_shift1 = zeros(Wavenumber_max, 1);
    for j = 1:Wavenumber_max
        Intensity_shift1(j) = exp(j/(Wavenumber_max*0.5)) - 0.5;
    end
    a = -0.00178143846614472*0.1; b = 1.05644816081515;
    c = -0.0681439987249108*0.1;  d = -0.02;
    Product_S    = st.P / 40;
    Biomass_S    = st.X / 40;
    Viscosity_S  = st.Viscosity / 100;
    Time_S       = k / (T_val / h_val);
    Intensity_inc = a*Biomass_S + b*Product_S + c*Viscosity_S + d*Time_S;
    scaling_factor = 370000;
    base_spectrum = Intensity_inc * Intensity_shift1 * scaling_factor + reference_spectra;

    % NO NOISE (set to zeros)
    noise_free_spectrum = base_spectrum;

    % Peaks
    Gluc_increase = 800000*3/1400;
    PAA_increase  = 1700000/1000;
    Prod_increase = 100000;

    gp = @(center, width, scale) make_gauss_peak(Wavenumber_max, center, width, scale);
    tot_G   = gp(219,70,1) + gp(639,20,1/4.3) + gp(1053,100,1);
    tot_PAA = gp(419,60,1) + gp(839,15,1/4.3);
    tot_P   = gp(800,30,1) + gp(1200,30,1);

    K_G = 0.005;
    spectrum = noise_free_spectrum ...
             + tot_G * Gluc_increase * st.S / (K_G + st.S) ...
             + tot_PAA * PAA_increase * st.PAA ...
             + tot_P * Prod_increase * st.P;

    eval(sprintf('spec_%d = spectrum;', idx));
end

save('-v7', 'tests/fixtures/raman_noise_free.mat', ...
     'spec_1', 'spec_2', 'spec_3', 'spec_4', 'k_values');

% ==========================================================
% Fixture D:  pls_step reference — Substrate_prediction.m
% on one of the noise-free spectra from Fixture C.
% ==========================================================
load(fullfile('..', 'IndPenSim_V2.01', 'PAA_PLS_model.mat'));
No_LV = 4;
input_spec = spec_2;   % reuse noise-free spectrum at state 2 (k=200)

sg      = sgolayfilt(input_spec, 2, 5);
sg_diff = diff(sg);
peaks   = sg_diff([350:500 800:860]);
paa_pred_scalar = peaks' * b(No_LV, :)';

save('-v7', 'tests/fixtures/pls_step_fixture.mat', ...
     'input_spec', 'paa_pred_scalar');

disp('wrote tests/fixtures/{smooth,savgol,raman_noise_free,pls_step}_fixture.mat');
