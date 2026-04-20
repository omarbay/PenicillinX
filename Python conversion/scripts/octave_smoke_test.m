% Smoke test: does Octave sgolayfilt agree with scipy savgol_filter to ~1e-12?
% Run in Octave:  octave scripts/octave_smoke_test.m
pkg load signal

x = sin(linspace(0, 10*pi, 200))' + 0.1 * cos(linspace(0, 30*pi, 200))';
y = sgolayfilt(x, 2, 5);
save('-v7', 'scripts/octave_smoke_input.mat', 'x', 'y');
disp('wrote scripts/octave_smoke_input.mat');
