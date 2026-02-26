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

% Move all arrays to GPU
a_grid = gpuArray(a_grid);
z_grid = gpuArray(z_grid);
pi_z   = gpuArray(pi_z);

% Use gputimeit for proper GPU timing (includes GPU synchronization)
f_interp = @() fun_vfi_howard_interp1(n_a_fine,a_grid,z_grid,pi_z,ReturnFn,Params,vfoptions);
f_manual = @() fun_vfi_howard_manual_precomp(n_a_fine,a_grid,z_grid,pi_z,ReturnFn,Params,vfoptions);

g = gpuDevice;
wait(g);

% Warm-up to avoid first-call/JIT overhead dominating the benchmark
f_interp();
wait(g);
f_manual();
wait(g);

T=100;
time_interp=zeros(1,T);
time_manual=zeros(1,T);
for tt=1:T
    disp('Benchmarking VFI with interp1 in Howard (GPU)...')
    time_interp(tt) = gputimeit(f_interp);

    disp('Benchmarking VFI with manual interpolation in Howard (GPU)...')
    time_manual(tt) = gputimeit(f_manual);
end

% Run once to compare numerical outputs
[V, policy, info] = fun_vfi_howard_interp1(n_a_fine,a_grid,z_grid,pi_z,ReturnFn,Params,vfoptions);
[V3, policy3, info3] = fun_vfi_howard_manual_precomp(n_a_fine,a_grid,z_grid,pi_z,ReturnFn,Params,vfoptions);

errV = gather(max(abs(V3(:)-V(:))));
errP = gather(max(abs(policy3(:)-policy(:))));
err  = max(errP,errV);

fprintf('Time VFI with interp1 in Howard:              %.6f s\n', mean(time_interp))
fprintf('Time VFI with manual interpolation in Howard: %.6f s\n', mean(time_manual))
fprintf('Speed ratio (interp1/manual):                 %.3f\n', mean(time_interp)/mean(time_manual))
fprintf('Difference b/w two methods:                   %.6e\n', err)

figure
plot(a_grid,a_grid,'--')
hold on
plot(a_grid,policy(:,1))
hold on
plot(a_grid,policy(:,n_z))

