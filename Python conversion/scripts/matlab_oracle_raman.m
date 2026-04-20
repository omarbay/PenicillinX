% Regenerate oracle_data_raman.mat with Raman_spec = 2 in MATLAB.
%
% Unlike scripts/octave_oracle_raman.m, this version:
%   - uses MATLAB's native smooth() (Curve Fitting Toolbox), not the
%     scripts/smooth.m shim;
%   - uses MATLAB's ode45 directly (no Octave lsode fallback),
%     which matches the original IndPenSim oracle exactly.
%
% Because MATLAB's ode45 is what produced the committed
% IndPenSim_V2.01/oracle_data.mat (non-Raman), running this in MATLAB
% gives a Raman oracle whose underlying state matches the Python JAX
% dopri5 trajectory to the same ~10% that the existing test_oracle
% already validates.
%
% Usage (from repo root in MATLAB):
%   cd /path/to/penicillin-gym
%   run('Python conversion/scripts/matlab_oracle_raman.m')
%
% Then extract the compact .npz with:
%   cd "Python conversion"
%   python scripts/extract_matlab_oracle.py

addpath('IndPenSim_V2.01');
cd IndPenSim_V2.01

x0_mux = 0.41; x0_mup = 0.041;
alpha_kla = 85.0; PAA_c = 530000.0; N_conc_paa = 150000.0;

x0 = struct('S',1.0,'DO2',15.0,'O2',0.20,'X',0.5,'P',0.0,'V',58000.0,'Wt',62000.0, ...
    'pH',6.5,'T',297.0,'CO2outgas',0.038,'a0',0.5*(1/3),'a1',0.5*(2/3),'a3',0.0,'a4',0.0, ...
    'Culture_age',0.0,'PAA',1400.0,'NH3',1700.0,'mux',x0_mux,'mup',x0_mup);
par = Parameter_list(x0, alpha_kla, N_conc_paa, PAA_c);

h = 0.2; T = 230; Batch_time = 0:h:T;

Ctrl_flags = struct('SBC',0,'PRBS',0,'Fixed_Batch_length',0,'IC',0,'Inhib',2,'Dis',1, ...
    'Faults',0,'Vis',0,'Raman_spec',2,'Batch_Num',1,'T_sp',298.0,'pH_sp',6.5, ...
    'Off_line_m',12,'Off_line_delay',4);

z = zeros(length(Batch_time), 1);
Xd = struct();
names = {'distMuP','distMuX','distcs','distcoil','distabc','distPAA','distTcin', ...
         'distO_2in','Fg','Fs','Foil','F_discharge_cal','pressure','Fpaa','Fw', ...
         'viscosity','NH3_shots'};
for i = 1:length(names)
    Xd.(names{i}) = createChannel('','','h',Batch_time, z);
end

rand('state', 0); randn('state', 0);
disp('Running MATLAB oracle with Raman_spec=2...');
[X] = indpensim(@fctrl_indpensim, Xd, x0, h, T, 1, par, Ctrl_flags);

save('oracle_data_raman.mat', 'X', 'x0', 'par', 'Xd', 'Ctrl_flags', '-v7');
disp('Saved IndPenSim_V2.01/oracle_data_raman.mat (MATLAB, Raman_spec=2)');
