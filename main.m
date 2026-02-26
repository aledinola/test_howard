clear,clc,close all
% This code compares the performance of VFI with interp1 and manual interpolation in Howard policy iteration.
% interp1 is always used in the VFI loop, but the policy evaluation step in Howard iteration is done with interp1 in one case and manual interpolation in the other case.
% To run this script, you need to have these functions in your path:
% - fun_vfi_howard_interp1.m
% - fun_vfi_howard_manual_precomp.m
% - Aiyagari1994_ReturnFn.m
% - veclinspace.m
% and of course the VFIToolkit-matlab

addpath(genpath('C:\Users\aledi\Documents\GitHub\VFIToolkit-matlab'))

%% -------- Logging setup (TXT) -------------------------------------------

% Write to current directory; change to a full path if you prefer:
logName = 'results2.txt';

fid = fopen(logName,'w');
assert(fid>0, 'Could not open log file for writing: %s', logName);

cleanupObj = onCleanup(@() fclose(fid)); % ensures file closes even on error

% MATLAB version info
v = ver('MATLAB');  % has .Version and .Release like '(R2025b)'
fprintf(fid, '=== Benchmark log ===\n');
fprintf(fid, 'MATLAB Release: %s\n', v.Release);
fprintf(fid, 'MATLAB Version: %s\n', v.Version);
fprintf(fid, 'Platform: %s\n', computer('arch'));
fprintf(fid, '------------------------------------------------------------\n');

%% -------- Model setup ----------------------------------------------------
% Size of the grids
n_a = 600;
n_z = 11;
n_a_fine = 20;

% Parameters
Params.r       = 0.03;
Params.w       = 1;
Params.beta    = 0.9;
Params.crra    = 3;
Params.rho     = 0.6;
Params.sig_eps = 0.2;

% Discretize the exogenous shock process
Tauchen_q = 3;
tauchenoptions.parallel = 0;
[z_grid,pi_z] = discretizeAR1_Tauchen(0,Params.rho,Params.sig_eps,n_z,Tauchen_q);
z_grid = exp(z_grid);

% Set grid for asset holdings
a_min  = 0;
a_max  = 25;
a_grid = a_min + (a_max-a_min) * (linspace(0,1,n_a).^3)';

% Return function
ReturnFn = @(aprime,a,z,w,r,crra) Aiyagari1994_ReturnFn(aprime,a,z,w,r,crra);

% Set options for VFI
vfoptions.max_iter    = 1000;
vfoptions.tol         = 1e-8;
vfoptions.howard_iter = 80;
vfoptions.verbose     = 0;

% Log key settings
fprintf(fid, 'Grid sizes: n_a=%d, n_z=%d, n_a_fine=%d\n', n_a, n_z, n_a_fine);
fprintf(fid, 'Params: r=%.4f, w=%.4f, beta=%.4f, crra=%.4f, rho=%.4f, sig_eps=%.4f\n', ...
    Params.r, Params.w, Params.beta, Params.crra, Params.rho, Params.sig_eps);
fprintf(fid, 'VFI options: max_iter=%d, tol=%.1e, howard_iter=%d\n', ...
    vfoptions.max_iter, vfoptions.tol, vfoptions.howard_iter);
fprintf(fid, '------------------------------------------------------------\n');

%% -------- GPU setup ------------------------------------------------------
% Move all arrays to GPU
a_grid = gpuArray(a_grid);
z_grid = gpuArray(z_grid);
pi_z   = gpuArray(pi_z);

g = gpuDevice;
wait(g);

% Log GPU info
fprintf(fid, 'GPU Device:\n');
fprintf(fid, '  Name: %s\n', g.Name);
fprintf(fid, '  ComputeCapability: %s\n', g.ComputeCapability);
fprintf(fid, '  DriverVersion: %s\n', g.DriverVersion);
fprintf(fid, '  ToolkitVersion: %s\n', g.ToolkitVersion);
fprintf(fid, '  TotalMemory(GB): %.3f\n', g.TotalMemory/1024^3);
fprintf(fid, '------------------------------------------------------------\n');

%% -------- Timing ---------------------------------------------------------
% Use gputimeit for proper GPU timing (includes GPU synchronization)
f_interp = @() fun_vfi_howard_interp1(n_a_fine,a_grid,z_grid,pi_z,ReturnFn,Params,vfoptions);
f_manual = @() fun_vfi_howard_manual_precomp(n_a_fine,a_grid,z_grid,pi_z,ReturnFn,Params,vfoptions);

% Warm-up to avoid first-call/JIT overhead dominating the benchmark
f_interp(); wait(g);
f_manual(); wait(g);

T = 100;
time_interp = zeros(1,T);
time_manual = zeros(1,T);

for tt = 1:T
    disp('Benchmarking VFI with interp1 in Howard (GPU)...')
    time_interp(tt) = gputimeit(f_interp);

    disp('Benchmarking VFI with manual interpolation in Howard (GPU)...')
    time_manual(tt) = gputimeit(f_manual);
end

%% -------- Output check ---------------------------------------------------
[V,  policy,  info ] = fun_vfi_howard_interp1(n_a_fine,a_grid,z_grid,pi_z,ReturnFn,Params,vfoptions);
[V3, policy3, info3] = fun_vfi_howard_manual_precomp(n_a_fine,a_grid,z_grid,pi_z,ReturnFn,Params,vfoptions);

errV = gather(max(abs(V3(:)-V(:))));
errP = gather(max(abs(policy3(:)-policy(:))));
err  = max(errP,errV);

%% -------- Summary stats --------------------------------------------------
m_interp = mean(time_interp);  s_interp = std(time_interp);  med_interp = median(time_interp);
m_manual = mean(time_manual);  s_manual = std(time_manual);  med_manual = median(time_manual);
ratio    = m_interp / m_manual;

% Print to Command Window
fprintf('Time VFI with interp1 in Howard:              %.6f s\n', m_interp)
fprintf('Time VFI with manual interpolation in Howard: %.6f s\n', m_manual)
fprintf('Speed ratio (interp1/manual):                 %.3f\n', ratio)
fprintf('Difference b/w two methods:                   %.6e\n', err)

% Write to TXT
fprintf(fid, 'Timing repetitions: T=%d\n', T);
fprintf(fid, 'interp1 Howard (GPU): mean=%.6f s, std=%.6f s, median=%.6f s\n', m_interp, s_interp, med_interp);
fprintf(fid, 'manual Howard (GPU): mean=%.6f s, std=%.6f s, median=%.6f s\n', m_manual, s_manual, med_manual);
fprintf(fid, 'Speed ratio (interp1/manual): %.6f\n', ratio);
fprintf(fid, 'Max abs diff: errV=%.6e, errP=%.6e, err=max=%.6e\n', errV, errP, err);

% Optional: log raw timing vectors (comment out if you prefer smaller logs)
fprintf(fid, '------------------------------------------------------------\n');
fprintf(fid, 'Raw times (seconds)\n');
fprintf(fid, 'time_interp = [%s]\n', sprintf('%.6g ', time_interp));
fprintf(fid, 'time_manual = [%s]\n', sprintf('%.6g ', time_manual));
fprintf(fid, '\n');

% Make sure it is written to disk immediately
fclose(fid);

%% -------- Figure ---------------------------------------------------------
figure
plot(a_grid,a_grid,'--')
hold on
plot(a_grid,policy(:,1))
hold on
plot(a_grid,policy(:,n_z))