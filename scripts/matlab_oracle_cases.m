function matlab_oracle_cases()
% Oracle Runner: deterministic-parity cases (Tier 1)
%
% Runs the same deterministic batch as oracle_runner.m but sweeps the
% Faults and Inhib flags. Each case saves a separate .mat alongside the
% baseline oracle_data.mat so the Python side can replay-verify each one.
%
% Cases (all share oracle_runner.m's x0/par/Xd; disturbances are zero):
%   fault1_aeration    Faults=1, Inhib=2  - Fg stuck at 20 on k=[100,120] U [500,550]
%   fault2_pressure    Faults=2, Inhib=2  - pressure stuck at 2 bar
%   fault3_substrate   Faults=3, Inhib=2  - Fs stuck
%   fault4_base        Faults=4, Inhib=2  - Fb stuck
%   fault5_coolant     Faults=5, Inhib=2  - Fc stuck
%   fault7_temp_sensor Faults=7, Inhib=2  - T sensor drifts to +0.4 K
%   fault8_ph_sensor   Faults=8, Inhib=2  - pH sensor drifts to +0.1
%   inhib0_none        Faults=0, Inhib=0  - no kinetic inhibition
%   inhib1_partial     Faults=0, Inhib=1  - inhibition of DO2/T/pH only
%
% Output: oracle_cases/<case_name>.mat each containing X, x0, par, Xd, Ctrl_flags.
%
% Run this from the IndPenSim_V2.01 source tree (it needs indpensim.m,
% fctrl_indpensim.m, Parameter_list.m and createChannel.m on the path), then
% copy the generated .mat files into tests/oracle_cases/ here.
% tests/test_oracle_cases_parity.py globs that directory, so new cases are
% picked up with no change to the Python side.

% --- shared setup (deterministic, identical to oracle_runner.m) ---
x0_mux = 0.41;
x0_mup = 0.041;
alpha_kla = 85.0;
PAA_c = 530000.0;
N_conc_paa = 150000.0;

x0 = struct();
x0.S = 1.0;
x0.DO2 = 15.0;
x0.O2 = 0.20;
x0.X = 0.5;
x0.P = 0.0;
x0.V = 58000.0;
x0.Wt = 62000.0;
x0.pH = 6.5;
x0.T = 297.0;
x0.CO2outgas = 0.038;
x0.a0 = 0.5 * (1/3);
x0.a1 = 0.5 * (2/3);
x0.a3 = 0.0;
x0.a4 = 0.0;
x0.Culture_age = 0.0;
x0.PAA = 1400.0;
x0.NH3 = 1700.0;
x0.mux = x0_mux;
x0.mup = x0_mup;

par = Parameter_list(x0, alpha_kla, N_conc_paa, PAA_c);

h = 0.2;
T = 230;
Batch_time = 0:h:T;

% Zero disturbances (deterministic).
z = zeros(length(Batch_time), 1);
Xd = struct();
Xd.distMuP    = createChannel('','','h',Batch_time,z);
Xd.distMuX    = createChannel('','','h',Batch_time,z);
Xd.distcs     = createChannel('','','h',Batch_time,z);
Xd.distcoil   = createChannel('','','h',Batch_time,z);
Xd.distabc    = createChannel('','','h',Batch_time,z);
Xd.distPAA    = createChannel('','','h',Batch_time,z);
Xd.distTcin   = createChannel('','','h',Batch_time,z);
Xd.distO_2in  = createChannel('','','h',Batch_time,z);
Xd.Fg              = createChannel('','','h',Batch_time,z);
Xd.Fs              = createChannel('','','h',Batch_time,z);
Xd.Foil            = createChannel('','','h',Batch_time,z);
Xd.F_discharge_cal = createChannel('','','h',Batch_time,z);
Xd.pressure        = createChannel('','','h',Batch_time,z);
Xd.Fpaa            = createChannel('','','h',Batch_time,z);
Xd.Fw              = createChannel('','','h',Batch_time,z);
Xd.viscosity       = createChannel('','','h',Batch_time,z);
Xd.NH3_shots       = createChannel('','','h',Batch_time,z);

% Cases: name, Faults, Inhib.
cases = {
    'fault1_aeration',   1, 2;
    'fault2_pressure',   2, 2;
    'fault3_substrate',  3, 2;
    'fault4_base',       4, 2;
    'fault5_coolant',    5, 2;
    'fault7_temp_sensor', 7, 2;
    'fault8_ph_sensor',  8, 2;
    'inhib0_none',       0, 0;
    'inhib1_partial',    0, 1;
};

out_dir = 'oracle_cases';
if ~exist(out_dir, 'dir'); mkdir(out_dir); end

for i = 1:size(cases, 1)
    case_name   = cases{i, 1};
    case_faults = cases{i, 2};
    case_inhib  = cases{i, 3};

    Ctrl_flags = struct();
    Ctrl_flags.SBC = 0;
    Ctrl_flags.PRBS = 0;
    Ctrl_flags.Fixed_Batch_length = 0;
    Ctrl_flags.IC = 0;
    Ctrl_flags.Inhib = case_inhib;
    Ctrl_flags.Dis = 1;
    Ctrl_flags.Faults = case_faults;
    Ctrl_flags.Vis = 0;
    Ctrl_flags.Raman_spec = 0;
    Ctrl_flags.Batch_Num = 1;
    Ctrl_flags.T_sp = 298.0;
    Ctrl_flags.pH_sp = 6.5;
    Ctrl_flags.Off_line_m = 12;
    Ctrl_flags.Off_line_delay = 4;
    Ctrl_flags.plots = 0;

    fprintf('Running case %d/%d: %s (Faults=%d, Inhib=%d)...\n', ...
            i, size(cases, 1), case_name, case_faults, case_inhib);
    [X] = indpensim(@fctrl_indpensim, Xd, x0, h, T, 1, par, Ctrl_flags);

    out_path = fullfile(out_dir, [case_name '.mat']);
    save(out_path, 'X', 'x0', 'par', 'Xd', 'Ctrl_flags');
    fprintf('  saved %s\n', out_path);
end

fprintf('All %d cases generated in %s/\n', size(cases, 1), out_dir);
end
