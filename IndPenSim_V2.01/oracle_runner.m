function oracle_runner()
% Oracle Runner for IndPenSim Verification
% Runs a deterministic batch and exports inputs and outputs to .mat
% Usage: Run this in MATLAB to generate 'oracle_data.mat'

% 1. Setup Parameters (Deterministic)
x0_mux = 0.41;
x0_mup = 0.041;
alpha_kla = 85.0;
PAA_c = 530000.0;
N_conc_paa = 150000.0; 

% 2. Initial Conditions (Deterministic)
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

% 3. Parameters
% Ensure Parameter_list is on path (it's in current dir)
par = Parameter_list(x0, alpha_kla, N_conc_paa, PAA_c);

% 4. Simulation Settings
h = 0.2;
T = 230; % Standard batch length
Batch_time = 0:h:T;

% 5. Control Flags
Ctrl_flags = struct();
Ctrl_flags.SBC = 0;      % Recipe
Ctrl_flags.PRBS = 0;     % No operator noise
Ctrl_flags.Fixed_Batch_length = 0;
Ctrl_flags.IC = 0;
Ctrl_flags.Inhib = 2;    % Full inhibition
Ctrl_flags.Dis = 1;      % Disturbances enabled logic (but input will be zero)
Ctrl_flags.Faults = 0;   % No faults
Ctrl_flags.Vis = 0;      % Simulated viscosity
Ctrl_flags.Raman_spec = 0;
Ctrl_flags.Batch_Num = 1;
Ctrl_flags.T_sp = 298.0; % Setpoints
Ctrl_flags.pH_sp = 6.5;
Ctrl_flags.Off_line_m = 12; % Off-line measurement sampling rate
Ctrl_flags.Off_line_delay = 4; % Off-line measurement delay

% 6. Disturbances (Zero for oracle test parity on logic)
% Creating deterministic (zero) disturbance channels
Xd = struct();
z = zeros(length(Batch_time), 1);
% Helper to create channel struct manually if createChannel not available or complex
% But createChannel.m exists in dir.
Xd.distMuP = createChannel('','','h',Batch_time, z);
Xd.distMuX = createChannel('','','h',Batch_time, z);
Xd.distcs = createChannel('','','h',Batch_time, z);
Xd.distcoil = createChannel('','','h',Batch_time, z);
Xd.distabc = createChannel('','','h',Batch_time, z);
Xd.distPAA = createChannel('','','h',Batch_time, z);
Xd.distTcin = createChannel('','','h',Batch_time, z);
Xd.distO_2in = createChannel('','','h',Batch_time, z);
Xd.Fg = createChannel('','','h',Batch_time, z); 
Xd.Fs = createChannel('','','h',Batch_time, z);
Xd.Foil = createChannel('','','h',Batch_time, z);
Xd.F_discharge_cal = createChannel('','','h',Batch_time, z);
Xd.pressure = createChannel('','','h',Batch_time, z);
Xd.Fpaa = createChannel('','','h',Batch_time, z);
Xd.Fw = createChannel('','','h',Batch_time, z);
Xd.viscosity = createChannel('','','h',Batch_time, z);
Xd.NH3_shots = createChannel('','','h',Batch_time, z);

% 7. Run Simulation
% Use solv=1 (ode45) to match JAX dopri5
disp('Running Oracle Simulation...');
[X] = indpensim(@fctrl_indpensim, Xd, x0, h, T, 1, par, Ctrl_flags); 

% 8. Save Results
save('oracle_data.mat', 'X', 'x0', 'par', 'Xd', 'Ctrl_flags');
disp('Saved oracle_data.mat');
end
