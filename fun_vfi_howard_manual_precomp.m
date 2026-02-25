function [V_new, policy_new, info] = fun_vfi_howard_manual_precomp(n_a_fine,a_grid,z_grid,pi_z,ReturnFn,Params,vfoptions)
% FUN_VFI_HOWARD Solve a discrete-asset VFI problem with Howard improvement.
%   States:  (a,z)
%   Choice:  a' in a_grid
%
% Inputs
%   a_grid   [n_a x 1] asset grid, gpu array
%   z_grid   [n_z x 1] exogenous shock grid, gpu array
%   pi_z     [n_z x n_z] transition matrix, rows sum to one, gpu array
%   ReturnFn function handle for one-period return
%   Params   struct with model parameters (must include beta)
%
% Outputs
%   V          [n_a x n_z] value function
%   policy_idx [n_a x n_z] indices of optimal a'
%   policy_a   [n_a x n_z] optimal a' values
%   info       struct with convergence diagnostics

%% Input checks
if ~isvector(a_grid)
    error('a_grid must be a vector.');
end
if ~isvector(z_grid)
    error('z_grid must be a vector.');
end
if ~isstruct(Params)
    error('Params must be a structure.')
end

n_a = numel(a_grid);
n_z = numel(z_grid);
a_grid = a_grid(:);
z_grid = z_grid(:);

if ~isequal(size(pi_z), [n_z, n_z])
    error('pi_z must be n_z x n_z.');
end

%% Unpack
max_iter    = vfoptions.max_iter;
tol         = vfoptions.tol;
howard_iter = vfoptions.howard_iter;
verbose     = vfoptions.verbose;
beta        = Params.beta;

if beta < 0 || beta >= 1
    error('beta must satisfy 0 <= beta < 1.');
end

%% Precomputations
a_idx  = gpuArray((1:n_a)');
pi_z_transpose = pi_z';

% Precompute return matrix R(a',a,z): first dim is choice a', second is current a.
ap = reshape(a_grid, [n_a, 1, 1]);
a  = reshape(a_grid, [1, n_a, 1]);
z  = reshape(z_grid, [1, 1, n_z]);
R = arrayfun(ReturnFn, ap, a, z, Params.w, Params.r, Params.crra);

%% Value function iteration loop

V = zeros(n_a, n_z,'gpuArray');
dist = inf;
it = 0;

while it < max_iter && dist > tol

    EV = V * pi_z_transpose; % EV(iap,z_c) = E[V(a'=iap,z') | z]

    V_new      = zeros(n_a, n_z,'gpuArray');
    policy_new = zeros(n_a, n_z,'gpuArray'); % Policy values (a')
    U_pol      = zeros(n_a, n_z,'gpuArray'); 
    for z_c = 1:n_z
        % RHS is (a',a)
        RHS = R(:, :, z_c) + beta * EV(:, z_c);
        % pol_tmp is (1,a)
        [~, pol_tmp] = max(RHS, [], 1); 
        lb = max(pol_tmp-1,1);
        ub = min(pol_tmp+1,n_a);
        aprime_fine = veclinspace(a_grid(lb)',a_grid(ub)',n_a_fine);
        % Recompute R(a',a,z) on finer grid for a', around a small bracket
        % R_fine is (a',a) with size [n_a_fine,n_a]
        R_fine = arrayfun(ReturnFn,aprime_fine,a,z_grid(z_c),Params.w,Params.r,Params.crra);
        RHS_fine = R_fine + beta * interp1(a_grid,EV(:, z_c),aprime_fine);
        [V_tmp, pol_tmp]  = max(RHS_fine, [], 1); % both 1 x n_a
        V_new(:,z_c)       = V_tmp(:);
        lin_ind           = pol_tmp(:) + (a_idx - 1) * n_a_fine;
        policy_new(:, z_c) = aprime_fine(lin_ind); 
        U_pol(:,z_c)       = R_fine(lin_ind);
    end

    % Howard policy evaluation for fixed policy_new.
    if howard_iter > 0
        % Locate left indices using discretize
        ind = discretize(policy_new, [a_grid; inf]);
        ind = min(ind, n_a-1); % [n_a,n_z]

        % Weights on left point
        omega = (a_grid(ind+1) - policy_new) ./ (a_grid(ind+1) - a_grid(ind));
        omega = max(min(omega, 1), 0); % [n_a,n_z]

        V_h = V_new;
        for h = 1:howard_iter
            EV_h = V_h * pi_z_transpose; % (a',z)
            
            for z_c=1:n_z 
                % EV_h_interp is [n_a,1]
                EV_h_interp = omega(:,z_c).*EV_h(ind(:,z_c),z_c)+(1-omega(:,z_c)).*EV_h(ind(:,z_c)+1,z_c);
                V_h(:,z_c) = U_pol(:,z_c)+beta*EV_h_interp;
            end
        end
        V_new = V_h;
    end

    dist = gather(max(abs(V(:) - V_new(:))));

    if verbose 
        fprintf('fun_vfi_howard: iter %d, sup norm = %f \n', it, dist);
    end

    V = V_new;
    it = it+1;
end

info = struct();
info.iterations  = it;
info.distance    = dist;
info.converged   = dist <= tol;
info.max_iter    = max_iter;
info.tol         = tol;
info.howard_iter = howard_iter;

if verbose && ~info.converged
    fprintf('fun_vfi_howard: did not converge within max_iter (%d). Final sup norm %.3e\n', max_iter, dist);
end

end %end function 

