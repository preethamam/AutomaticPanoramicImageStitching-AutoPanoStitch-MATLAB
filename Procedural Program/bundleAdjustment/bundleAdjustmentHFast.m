function [G, info] = bundleAdjustmentHFast(input, pairs, N, seed, varargin)
    % BUNDLEADJUSTMENTHFAST  Planar (homography) bundle adjustment following the
    % method of Brown & Lowe, "Automatic Panoramic Image Stitching using
    % Invariant Features", IJCV 74(1), 2007, Section 4, applied to a planar
    % homography camera model in place of the paper's rotation + focal model.
    %
    %   G = bundleAdjustmentHFast(input, pairs, N, seed, 'Name', Value, ...)
    %   [G, info] = bundleAdjustmentHFast(...)
    %
    % bundleAdjustmentRKfFast uses it for flat scenes.
    %
    % WHAT FOLLOWS SECTION 4 OF THE PAPER
    %   - Residuals in image coordinates (Eq. 14-15):
    %         r = u_i - Pi(G_i^-1 * G_j * u_j)
    %     summed over every match of every image pair. The paper uses both
    %     directions (Eq. 13): set 'OneDirection' to false for that. The
    %     default (true) measures residuals in image i only.
    %   - Huber robust error (Eq. 16): h(x) = |x|^2 if |x| < sigma, else
    %     2*sigma*|x| - sigma^2, with sigma = 'Huber' (paper: 2 px). It is
    %     solved by IRLS with sqrt weights, and step acceptance uses the true
    %     Huber cost.
    %   - Levenberg-Marquardt with prior-covariance damping (Eq. 18):
    %         (J'J + lambda * Cp^-1) * Phi = -J'r
    %   - With 'Incremental' true (the default is false: one joint adjustment
    %     of all images), images are added incrementally: seed first, then the
    %     image with the most matches to the images already adjusted. All
    %     adjusted images are re-optimized after each addition.
    %   - Analytic Jacobians via the chain rule, using a local (multiplicative)
    %     update of each image's homography.
    %
    % WHAT DOES NOT FOLLOW THE PAPER (the paper has only a rotation model)
    %   - Parameters: per image, 8 (projective), 6 (affine), 4 (similarity) or
    %     2 (translation) homography parameters, instead of 3 rotation angles
    %     and a focal length.
    %   - Prior standard deviations for those parameters (they have no
    %     counterpart in the paper; chosen by analogy with sigma_theta = pi/16):
    %         linear terms (scale/rotation/shear): PriorSigma
    %         translation: PriorSigma * s pixels
    %         perspective (H31, H32): PriorSigma / s
    %     where s is the median image size (max(height, width)).
    %   - Optional affine / similarity / translation models to limit scale and
    %     perspective drift on flat translational scans. They start from fits to
    %     the matches of each pair, not from G0: a chain of homographies can
    %     drift so far that no simpler model fits it.
    %
    % INPUTS
    %   input : unused
    %   pairs : 1xE struct with fields .i, .j (image indices), .Ui, .Uj (Kx2
    %           matched pixel coordinates [x y]), optional .w (Kx1 weights)
    %   N     : number of images
    %   seed  : gauge image (its homography is fixed to the identity)
    %
    % NAME/VALUE OPTIONS
    %   'G0'                : 1xN cell of initial image-to-canvas homographies
    %                         (required)
    %   'ImageSizes'        : Nx2 or Nx3 [height width (channels)]
    %   'Model'             : 'projective' (default) | 'affine' | 'similarity' |
    %                         'translation'
    %   'OneDirection'      : true (default, residuals in image i only) | false (both images, paper)
    %   'Huber'             : Huber sigma in pixels (default 2; 0 or Inf = plain least squares)
    %   'MaxIters'          : LM iterations for the final full adjustment (default 50)
    %   'MaxItersPerStep'   : LM iterations after each image is added (default 10)
    %   'Incremental'       : false (default, one joint adjustment) | true (add images one at a time, paper)
    %   'Lambda'            : initial LM damping (default 1e-3)
    %   'PriorSigma'        : prior standard deviation of the linear terms (default pi/16)
    %   'FunctionTolerance' : stop when the relative cost decrease is below this (default 1e-6)
    %   'MaxMatches'        : cap on matches per pair (default Inf)
    %   'SubsampleMode'     : 'random' (default) | 'grid' | 'polar'
    %   'SubsampleGridBins' : [rows cols] (default [4 4])
    %   'SubsamplePolarBins': [nAngles nRadii] (default [12 5])
    %   'Verbose'           : default false
    %   'RegProj', 'RegDet', 'UseLSQ' : accepted for compatibility and ignored
    %
    % OUTPUTS
    %   G    : 1xN cell of refined homographies, normalized so H(3,3) = 1.
    %          G{seed} = eye(3). Images not connected to the seed keep G0,
    %          expressed relative to the seed.
    %   info : struct with fields cost0, cost, rmse0, rmse, iters, time, order,
    %          model, numResiduals (measured points; each has an x and a y error)

    arguments
        input %#ok<INUSA>
        pairs (1, :) struct
        N (1, 1) double {mustBeInteger, mustBePositive}
        seed (1, 1) double {mustBeInteger, mustBePositive}
    end

    arguments (Repeating)
        varargin
    end

    tStart = tic;
    opts = parseOpts(varargin{:});

    if isempty(opts.G0) || numel(opts.G0) ~= N
        error('bundleAdjustmentHFast:G0', '''G0'' must be a 1x%d cell of 3x3 homographies.', N);
    end

    % ---- Initial homographies, re-expressed so that G{seed} = I ----------
    Gst = zeros(3, 3, N);

    for i = 1:N
        Gst(:, :, i) = normalizeH(double(opts.G0{i}));
    end

    Gs = Gst(:, :, seed);

    for i = 1:N
        Gst(:, :, i) = normalizeH(Gs \ Gst(:, :, i));
    end

    Gst(:, :, seed) = eye(3);
    G0st = Gst;

    % ---- Image sizes ------------------------------------------------------
    sizes = imageSizesFrom(opts.ImageSizes, pairs, N);
    s = median(max(sizes, [], 2));

    % ---- Model: basis of the local update and its prior sigmas ----------
    [B, sig] = modelBasis(opts.Model, opts.PriorSigma, s);

    % ---- Subsample matches (the same subset in every run) ----------------
    for e = 1:numel(pairs)
        M = size(pairs(e).Ui, 1);
        hasW = isfield(pairs, 'w') && ~isempty(pairs(e).w);

        if M > opts.MaxMatches
            [pairs(e).Ui, pairs(e).Uj, idx] = subsampleMatches(double(pairs(e).Ui), double(pairs(e).Uj), ...
                pairs(e).i, pairs(e).j, sizes(pairs(e).i, :), opts);

            if hasW, pairs(e).w = pairs(e).w(idx); end
        end

    end

    % ---- Observations: one per match and direction ----------------------
    obs = buildObservations(pairs, opts.OneDirection);

    if isempty(obs.a)
        G = squeeze(num2cell(Gst, [1 2]))';
        info = struct('cost0', 0, 'cost', 0, 'rmse0', 0, 'rmse', 0, 'iters', 0, ...
            'time', toc(tStart), 'order', seed, 'model', opts.Model, 'numResiduals', 0);
        return
    end

    delta = opts.Huber;
    if ~(delta > 0), delta = Inf; end

    % ---- Image order: seed, then most matches to the adjusted set ---------
    order = addOrder(pairs, N, seed);

    if ~strcmp(opts.Model, 'projective')
        Gst = chainPairFits(Gst, pairs, order, opts.Model);
    end

    [cost0, rmse0] = costOf(Gst, obs, true(1, numel(obs.a)), delta);

    if opts.Verbose
        fprintf('[BA-HF] model=%s, %d images (%d connected), %d residuals, Huber sigma=%g\n', ...
            opts.Model, N, numel(order), numel(obs.a), delta);
        fprintf('[BA-HF] initial cost %.6g, RMSE %.4f px\n', cost0, rmse0);
    end

    totalIters = 0;
    lambda = opts.Lambda;

    if opts.Incremental && numel(order) > 2
        inSet = false(1, N); inSet(order(1)) = true;

        for k = 2:numel(order)
            inSet(order(k)) = true;
            sel = inSet(obs.a) & inSet(obs.b);
            [Gst, it, lambda] = runLM(Gst, obs, sel, inSet, seed, B, sig, delta, lambda, ...
                opts.MaxItersPerStep, opts.FunctionTolerance);
            totalIters = totalIters + it;

            if opts.Verbose
                [c, r] = costOf(Gst, obs, sel, delta);
                fprintf('[BA-HF] added image %3d (%2d/%d): %2d iters, cost %.6g, RMSE %.4f px\n', ...
                    order(k), k, numel(order), it, c, r);
            end

        end

    end

    % ---- Final joint adjustment over all connected images ----------------
    inSet = false(1, N); inSet(order) = true;
    sel = inSet(obs.a) & inSet(obs.b);
    [Gst, it] = runLM(Gst, obs, sel, inSet, seed, B, sig, delta, max(lambda, opts.Lambda), ...
        opts.MaxIters, opts.FunctionTolerance);
    totalIters = totalIters + it;

    % Images never connected to the seed keep their initial homography.
    notIn = ~inSet;
    Gst(:, :, notIn) = G0st(:, :, notIn);
    Gst(:, :, seed) = eye(3);

    [cost1, rmse1] = costOf(Gst, obs, true(1, numel(obs.a)), delta);
    G = cell(1, N);

    for i = 1:N
        G{i} = normalizeH(Gst(:, :, i));
    end

    info = struct('cost0', cost0, 'cost', cost1, 'rmse0', rmse0, 'rmse', rmse1, ...
        'iters', totalIters, 'time', toc(tStart), 'order', order, 'model', opts.Model, ...
        'numResiduals', numel(obs.a));

    if opts.Verbose
        fprintf('[BA-HF] final cost %.6g, RMSE %.4f px (initial %.4f), %d LM iterations, %.2f s\n', ...
            cost1, rmse1, rmse0, totalIters, info.time);
    end

end

% ======================================================================
% Levenberg-Marquardt (Eq. 17-18)
% ======================================================================
function [Gst, it, lambda] = runLM(Gst, obs, sel, inSet, seed, B, sig, delta, lambda, maxIters, tol)
    % RUNLM Levenberg-Marquardt minimisation of the robust transfer error.
    %   [Gst, it, lambda] = runLM(Gst, obs, sel, inSet, seed, B, sig, delta, ...
    %       lambda, maxIters, tol)
    %   Optimizes the homographies of images in inSet (except the seed) using the
    %   observations selected by sel. Parameters are scaled by their prior sigmas
    %   (theta = sig .* phi), so lambda * I on phi equals lambda * Cp^-1 on theta.
    %
    % Inputs
    %   Gst      - 3x3xN image-to-canvas homographies
    %   obs      - observation struct from buildObservations
    %   sel      - 1xT logical mask of the observations to use
    %   inSet    - 1xN logical mask of the images to optimise
    %   seed     - index of the fixed (gauge) image
    %   B        - 3x3xP basis of the local update
    %   sig      - 1xP prior standard deviations
    %   delta    - Huber sigma in pixels (Inf = plain least squares)
    %   lambda   - initial LM damping
    %   maxIters - maximum number of LM iterations
    %   tol      - stop when the relative cost decrease is below this
    %
    % Outputs
    %   Gst    - refined homographies
    %   it     - number of LM iterations run
    %   lambda - final LM damping

    arguments
        Gst (3, 3, :) double
        obs (1, 1) struct
        sel (1, :) logical
        inSet (1, :) logical
        seed (1, 1) double {mustBeInteger, mustBePositive}
        B (3, 3, :) double
        sig (1, :) double
        delta (1, 1) double {mustBePositive}
        lambda (1, 1) double {mustBeNonnegative}
        maxIters (1, 1) double {mustBeNonnegative}
        tol (1, 1) double {mustBeNonnegative}
    end

    P = size(B, 3);
    free = find(inSet); free(free == seed) = [];
    it = 0;
    if isempty(free) || ~any(sel), return; end

    col = zeros(1, size(Gst, 3)); col(free) = 1:numel(free);
    nPar = P * numel(free);
    sub = selectObs(obs, sel);

    cost = evaluate(Gst, sub, delta);
    [A, g] = normalEquations(Gst, sub, col, B, sig, delta, nPar);

    while it < maxIters
        it = it + 1;
        accepted = false;

        while ~accepted
            [R, p] = chol(A + lambda * eye(nPar));

            if p ~= 0
                lambda = lambda * 10;
                if lambda > 1e10, return; end
                continue
            end

            phi = -(R \ (R' \ g));
            Gtry = applyUpdate(Gst, free, phi, B, sig);
            costTry = evaluate(Gtry, sub, delta);

            if costTry < cost
                accepted = true;
                relDec = (cost - costTry) / max(cost, eps);
                Gst = Gtry; cost = costTry;
                lambda = max(lambda / 10, 1e-12);

                if relDec < tol
                    return
                end

                [A, g] = normalEquations(Gst, sub, col, B, sig, delta, nPar);
            else
                lambda = lambda * 10;

                if lambda > 1e10
                    return
                end

            end

        end

    end

end

function Gst = applyUpdate(Gst, free, phi, B, sig)
    % APPLYUPDATE Apply one LM step to the free homographies.
    %   Gst = applyUpdate(Gst, free, phi, B, sig)
    %   G_i <- G_i * (I + sum_k theta_k * B_k), theta = sig .* phi
    %   phi is deliberately not required to be finite: runLM rejects a bad
    %   trial step through its cost instead of stopping with an error.
    %
    % Inputs
    %   Gst  - 3x3xN image-to-canvas homographies
    %   free - indices of the F images to update
    %   phi  - (P*F)x1 step in scaled parameters
    %   B    - 3x3xP basis of the local update
    %   sig  - 1xP prior standard deviations
    %
    % Outputs
    %   Gst - updated homographies, normalized so H(3,3) = 1

    arguments
        Gst (3, 3, :) double
        free (1, :) double {mustBeInteger, mustBePositive}
        phi (:, 1) double
        B (3, 3, :) double
        sig (1, :) double
    end

    P = size(B, 3);
    theta = reshape(phi, P, []) .* sig(:);
    Bm = reshape(B, 9, P);

    for t = 1:numel(free)
        D = reshape(Bm * theta(:, t), 3, 3);
        Gst(:, :, free(t)) = normalizeH(Gst(:, :, free(t)) * (eye(3) + D));
    end

end

function sub = selectObs(obs, sel)
    % SELECTOBS Selected observations, sorted and grouped by directed image pair.
    %   sub = selectObs(obs, sel)
    %
    % Inputs
    %   obs - observation struct from buildObservations
    %   sel - 1xT logical mask of the observations to keep
    %
    % Outputs
    %   sub - struct with fields
    %           ua, ub, w    points and weights of the R kept observations
    %           ga, gb       residual / source image of each group
    %           gid          1xR group index of each observation
    %           R, nG        number of observations and groups
    %           first, last  observation range of each group

    arguments
        obs (1, 1) struct
        sel (1, :) logical
    end

    idx = find(sel);
    a = obs.a(idx); b = obs.b(idx);
    [key, ~, gid] = unique([a(:), b(:)], 'rows');
    [gid, o] = sort(gid'); idx = idx(o);
    sub.ua = obs.ua(:, idx); sub.ub = obs.ub(:, idx); sub.w = obs.w(idx);
    sub.ga = key(:, 1)'; sub.gb = key(:, 2)'; sub.gid = gid;
    sub.R = numel(idx); sub.nG = size(key, 1);
    cnt = accumarray(gid(:), 1, [sub.nG, 1])';
    sub.last = cumsum(cnt); sub.first = sub.last - cnt + 1;   % rows of each group
end

function [x, proj, res, M9] = transfer(Gst, sub)
    % TRANSFER Map source points into the residual images.
    %   [x, proj, res, M9] = transfer(Gst, sub)
    %   x = G_a^-1 * G_b * u_b for every observation.
    %
    % Inputs
    %   Gst - 3x3xN image-to-canvas homographies
    %   sub - grouped observations from selectObs
    %
    % Outputs
    %   x    - 3xR homogeneous transferred points
    %   proj - 2xR transferred points in pixels
    %   res  - 2xR residuals u_a - proj
    %   M9   - 9xR per-observation Mab = G_a^-1 * G_b (column-major)

    arguments
        Gst (3, 3, :) double
        sub (1, 1) struct
    end

    nG = sub.nG; Mg = zeros(9, nG);

    for t = 1:nG
        Mg(:, t) = reshape(Gst(:, :, sub.ga(t)) \ Gst(:, :, sub.gb(t)), 9, 1);
    end

    M9 = Mg(:, sub.gid); u = sub.ub;
    x = [M9(1, :) .* u(1, :) + M9(4, :) .* u(2, :) + M9(7, :) .* u(3, :);
         M9(2, :) .* u(1, :) + M9(5, :) .* u(2, :) + M9(8, :) .* u(3, :);
         M9(3, :) .* u(1, :) + M9(6, :) .* u(2, :) + M9(9, :) .* u(3, :)];
    proj = x(1:2, :) ./ x(3, :);
    res = sub.ua - proj;
end

function [cost, rn] = evaluate(Gst, sub, delta)
    % EVALUATE Huber cost (Eq. 16) of residuals r = u_a - Pi(G_a^-1 G_b u_b).
    %   [cost, rn] = evaluate(Gst, sub, delta)
    %
    % Inputs
    %   Gst   - 3x3xN image-to-canvas homographies
    %   sub   - grouped observations from selectObs
    %   delta - Huber sigma in pixels (Inf = plain least squares)
    %
    % Outputs
    %   cost - weighted total Huber cost
    %   rn   - 1xR residual norms in pixels

    arguments
        Gst (3, 3, :) double
        sub (1, 1) struct
        delta (1, 1) double {mustBePositive}
    end

    [~, ~, res] = transfer(Gst, sub);
    rn = sqrt(sum(res .^ 2, 1));
    h = rn .^ 2;
    out = rn >= delta;
    h(out) = 2 * delta * rn(out) - delta ^ 2;
    cost = sum(sub.w .* h);
end

function [A, g] = normalEquations(Gst, sub, col, B, sig, delta, nPar)
    % NORMALEQUATIONS Gauss-Newton matrix and gradient of the robust cost.
    %   [A, g] = normalEquations(Gst, sub, col, B, sig, delta, nPar)
    %   J'WJ and J'Wr in scaled parameters, accumulated per directed image pair.
    %   Local update G <- G (I + D), D = sum_k theta_k B_k:
    %     image b (source):    dx = Mab * B_k * u_b
    %     image a (residual):  dx = -B_k * x
    %   dr = -dPi(x) * dx, with dPi = [1/x3 0 -p1/x3; 0 1/x3 -p2/x3].
    %   Huber is solved by IRLS: weight om = 1 inside sigma, sigma/|r| outside.
    %
    % Inputs
    %   Gst   - 3x3xN image-to-canvas homographies
    %   sub   - grouped observations from selectObs
    %   col   - 1xN parameter block of each image (0 = fixed)
    %   B     - 3x3xP basis of the local update
    %   sig   - 1xP prior standard deviations
    %   delta - Huber sigma in pixels (Inf = plain least squares)
    %   nPar  - total number of free parameters
    %
    % Outputs
    %   A - nPar x nPar matrix J'WJ
    %   g - nPar x 1 vector J'Wr

    arguments
        Gst (3, 3, :) double
        sub (1, 1) struct
        col (1, :) double {mustBeInteger, mustBeNonnegative}
        B (3, 3, :) double
        sig (1, :) double
        delta (1, 1) double {mustBePositive}
        nPar (1, 1) double {mustBeInteger, mustBeNonnegative}
    end

    [x, proj, res, M9] = transfer(Gst, sub);
    R = sub.R; P = size(B, 3);
    rn = sqrt(sum(res .^ 2, 1));
    om = ones(1, R); out = rn >= delta; om(out) = delta ./ rn(out);
    wt = (sub.w .* om)';                                      % Rx1 IRLS weights
    x3 = x(3, :); u = sub.ub;

    Ja1 = zeros(R, P); Ja2 = zeros(R, P); Jb1 = zeros(R, P); Jb2 = zeros(R, P);

    for k = 1:P
        Bk = B(:, :, k);
        % source image b
        q = Bk * u;
        dx = [M9(1, :) .* q(1, :) + M9(4, :) .* q(2, :) + M9(7, :) .* q(3, :);
              M9(2, :) .* q(1, :) + M9(5, :) .* q(2, :) + M9(8, :) .* q(3, :);
              M9(3, :) .* q(1, :) + M9(6, :) .* q(2, :) + M9(9, :) .* q(3, :)];
        Jb1(:, k) = -sig(k) * ((dx(1, :) - proj(1, :) .* dx(3, :)) ./ x3)';
        Jb2(:, k) = -sig(k) * ((dx(2, :) - proj(2, :) .* dx(3, :)) ./ x3)';
        % residual image a
        dx = -Bk * x;
        Ja1(:, k) = -sig(k) * ((dx(1, :) - proj(1, :) .* dx(3, :)) ./ x3)';
        Ja2(:, k) = -sig(k) * ((dx(2, :) - proj(2, :) .* dx(3, :)) ./ x3)';
    end

    r1 = res(1, :)'; r2 = res(2, :)';
    A = zeros(nPar); g = zeros(nPar, 1);

    for t = 1:sub.nG
        m = sub.first(t):sub.last(t);
        ca = col(sub.ga(t)); cb = col(sub.gb(t));
        w = wt(m);

        if ca > 0
            ia = P * (ca - 1) + (1:P);
            Wa1 = w .* Ja1(m, :); Wa2 = w .* Ja2(m, :);
            A(ia, ia) = A(ia, ia) + Ja1(m, :)' * Wa1 + Ja2(m, :)' * Wa2;
            g(ia) = g(ia) + Wa1' * r1(m) + Wa2' * r2(m);
        end

        if cb > 0
            ib = P * (cb - 1) + (1:P);
            Wb1 = w .* Jb1(m, :); Wb2 = w .* Jb2(m, :);
            A(ib, ib) = A(ib, ib) + Jb1(m, :)' * Wb1 + Jb2(m, :)' * Wb2;
            g(ib) = g(ib) + Wb1' * r1(m) + Wb2' * r2(m);

            if ca > 0
                Mab = Ja1(m, :)' * Wb1 + Ja2(m, :)' * Wb2;
                A(ia, ib) = A(ia, ib) + Mab;
                A(ib, ia) = A(ib, ia) + Mab';
            end

        end

    end

    A = (A + A') / 2;
end

function [cost, rmse] = costOf(Gst, obs, sel, delta)
    % COSTOF Huber cost and RMSE of a subset of the observations.
    %   [cost, rmse] = costOf(Gst, obs, sel, delta)
    %
    % Inputs
    %   Gst   - 3x3xN image-to-canvas homographies
    %   obs   - observation struct from buildObservations
    %   sel   - 1xT logical mask of the observations to use
    %   delta - Huber sigma in pixels (Inf = plain least squares)
    %
    % Outputs
    %   cost - total Huber cost
    %   rmse - root mean square residual norm in pixels

    arguments
        Gst (3, 3, :) double
        obs (1, 1) struct
        sel (1, :) logical
        delta (1, 1) double {mustBePositive}
    end

    sub = selectObs(obs, sel);
    [cost, rn] = evaluate(Gst, sub, delta);
    rmse = sqrt(mean(rn .^ 2));
end

% ======================================================================
% Setup helpers
% ======================================================================
function obs = buildObservations(pairs, oneDirection)
    % BUILDOBSERVATIONS Flatten all matches into one observation list.
    %   obs = buildObservations(pairs, oneDirection)
    %
    % Inputs
    %   pairs        - struct array with fields i, j, Ui, Uj (Kx2 points) and
    %                  optional w (Kx1 weights)
    %   oneDirection - true: residuals in image i only; false: both images
    %
    % Outputs
    %   obs - struct with fields
    %           a, b  1xT residual / source image of each observation
    %           ua    2xT observed points in image a
    %           ub    3xT homogeneous source points in image b
    %           w     1xT weights

    arguments
        pairs (1, :) struct
        oneDirection (1, 1) logical
    end

    nP = numel(pairs);
    A = cell(1, nP); Bc = cell(1, nP); UA = cell(1, nP); UB = cell(1, nP); W = cell(1, nP);

    for e = 1:nP
        Ui = double(pairs(e).Ui); Uj = double(pairs(e).Uj);
        M = size(Ui, 1);
        if M == 0, continue; end

        if isfield(pairs, 'w') && ~isempty(pairs(e).w)
            w = double(pairs(e).w(:)');
        else
            w = ones(1, M);
        end

        i = pairs(e).i; j = pairs(e).j;
        % residual measured in image i: u_i - Pi(G_i^-1 G_j u_j)
        a = repmat(i, 1, M); b = repmat(j, 1, M);
        ua = Ui'; ub = [Uj'; ones(1, M)]; ww = w;

        if ~oneDirection
            % and in image j: u_j - Pi(G_j^-1 G_i u_i)
            a = [a, repmat(j, 1, M)]; b = [b, repmat(i, 1, M)];
            ua = [ua, Uj']; ub = [ub, [Ui'; ones(1, M)]]; ww = [ww, w];
        end

        A{e} = a; Bc{e} = b; UA{e} = ua; UB{e} = ub; W{e} = ww;
    end

    obs.a = [A{:}]; obs.b = [Bc{:}];
    obs.ua = [UA{:}]; obs.ub = [UB{:}]; obs.w = [W{:}];
    if isempty(obs.ua), obs.ua = zeros(2, 0); obs.ub = zeros(3, 0); end
end

function order = addOrder(pairs, N, seed)
    % ADDORDER Order in which images join the adjustment.
    %   order = addOrder(pairs, N, seed)
    %   Seed first; then repeatedly the image with the most matches to the set.
    %
    % Inputs
    %   pairs - struct array with fields i, j, Ui
    %   N     - number of images
    %   seed  - index of the reference image
    %
    % Outputs
    %   order - image indices; images not connected to the seed are left out

    arguments
        pairs (1, :) struct
        N (1, 1) double {mustBeInteger, mustBePositive}
        seed (1, 1) double {mustBeInteger, mustBePositive}
    end

    C = zeros(N);

    for e = 1:numel(pairs)
        m = size(pairs(e).Ui, 1);
        C(pairs(e).i, pairs(e).j) = C(pairs(e).i, pairs(e).j) + m;
        C(pairs(e).j, pairs(e).i) = C(pairs(e).j, pairs(e).i) + m;
    end

    inSet = false(1, N); inSet(seed) = true; order = seed;

    while true
        score = sum(C(inSet, :), 1); score(inSet) = 0;
        [best, k] = max(score);
        if best == 0, break; end
        inSet(k) = true; order(end + 1) = k; %#ok<AGROW>
    end

end

function sizes = imageSizesFrom(imageSizes, pairs, N)
    % IMAGESIZESFROM Image sizes from the option, or estimated from the matches.
    %   sizes = imageSizesFrom(imageSizes, pairs, N)
    %
    % Inputs
    %   imageSizes - Nx2 or Nx3 [height width (channels)], or [] to estimate
    %                the sizes from the extent of the matched points
    %   pairs      - struct array with fields i, j, Ui, Uj
    %   N          - number of images
    %
    % Outputs
    %   sizes - Nx2 [height width]

    arguments
        imageSizes (:, :) double
        pairs (1, :) struct
        N (1, 1) double {mustBeInteger, mustBePositive}
    end

    if ~isempty(imageSizes) && size(imageSizes, 1) >= N
        sizes = double(imageSizes(1:N, 1:2));
        return
    end

    sizes = zeros(N, 2);

    for e = 1:numel(pairs)
        for side = 1:2
            if side == 1, k = pairs(e).i; U = pairs(e).Ui; else, k = pairs(e).j; U = pairs(e).Uj; end
            if isempty(U), continue; end
            sizes(k, :) = max(sizes(k, :), 1.2 * [max(U(:, 2)), max(U(:, 1))]);
        end
    end

    sizes(all(sizes == 0, 2), :) = repmat(max(median(sizes(any(sizes, 2), :), 1), 1), nnz(all(sizes == 0, 2)), 1);
end

function [B, sig] = modelBasis(model, sp, s)
    % MODELBASIS Basis of the local homography update and its prior sigmas.
    %   [B, sig] = modelBasis(model, sp, s)
    %
    % Inputs
    %   model - 'projective' | 'affine' | 'similarity' | 'translation'
    %   sp    - prior standard deviation of the linear terms
    %   s     - typical image size in pixels
    %
    % Outputs
    %   B   - 3x3xP basis matrices (P = 8, 6, 4 or 2)
    %   sig - 1xP prior standard deviations

    arguments
        model (1, :) char
        sp (1, 1) double {mustBePositive}
        s (1, 1) double {mustBePositive}
    end

    E = @(m, n) full(sparse(m, n, 1, 3, 3));

    switch model
        case 'projective'
            B = cat(3, E(1,1), E(1,2), E(1,3), E(2,1), E(2,2), E(2,3), E(3,1), E(3,2));
            sig = [sp, sp, sp * s, sp, sp, sp * s, sp / s, sp / s];
        case 'affine'
            B = cat(3, E(1,1), E(1,2), E(1,3), E(2,1), E(2,2), E(2,3));
            sig = [sp, sp, sp * s, sp, sp, sp * s];
        case 'similarity'
            B = cat(3, E(1,1) + E(2,2), E(2,1) - E(1,2), E(1,3), E(2,3));
            sig = [sp, sp, sp * s, sp * s];
        case 'translation'
            B = cat(3, E(1,3), E(2,3));
            sig = [sp * s, sp * s];
        otherwise
            error('bundleAdjustmentHFast:Model', 'Model must be ''projective'', ''affine'', ''similarity'' or ''translation''.');
    end

end

function Gst = chainPairFits(Gst, pairs, order, model)
    % CHAINPAIRFITS Initial transforms chained from fits to the image pairs.
    %   Gst = chainPairFits(Gst, pairs, order, model)
    %   Each image is attached to the image before it in the order with which it
    %   shares the most matches.
    %
    % Inputs
    %   Gst   - 3x3xN image-to-canvas homographies; the first image of the order
    %           keeps its homography, the others in the order are replaced
    %   pairs - struct array with fields i, j, Ui, Uj
    %   order - image indices from addOrder, seed first
    %   model - 'affine' | 'similarity' | 'translation'
    %
    % Outputs
    %   Gst - 3x3xN transforms of the requested model

    arguments
        Gst (3, 3, :) double
        pairs (1, :) struct
        order (1, :) double {mustBeInteger, mustBePositive}
        model (1, :) char {mustBeMember(model, {'affine', 'similarity', 'translation'})}
    end

    numPts = arrayfun(@(p) size(p.Ui, 1), pairs);

    for k = 2:numel(order)
        new = order(k); placed = order(1:k - 1);
        links = ([pairs.i] == new & ismember([pairs.j], placed)) | ...
            ([pairs.j] == new & ismember([pairs.i], placed));
        [~, e] = max(numPts .* links);

        if pairs(e).i == new
            T = fitModel(double(pairs(e).Ui), double(pairs(e).Uj), model);
            Gst(:, :, new) = Gst(:, :, pairs(e).j) * T;
        else
            T = fitModel(double(pairs(e).Uj), double(pairs(e).Ui), model);
            Gst(:, :, new) = Gst(:, :, pairs(e).i) * T;
        end

    end

end

function H = fitModel(u, X, model)
    % FITMODEL Least-squares affine, similarity or translation between points.
    %   H = fitModel(u, X, model)
    %
    % Inputs
    %   u     - Mx2 points [x y]
    %   X     - Mx2 points [x y] that u is mapped to
    %   model - 'affine' | 'similarity' | 'translation'
    %
    % Outputs
    %   H - 3x3 matrix of the requested model

    arguments
        u (:, 2) double {mustBeFinite}
        X (:, 2) double {mustBeFinite}
        model (1, :) char {mustBeMember(model, {'affine', 'similarity', 'translation'})}
    end

    M = size(u, 1);

    switch model
        case 'affine'
            T = [u, ones(M, 1)] \ X;              % 3x2
            H = [T'; 0 0 1];
        case 'similarity'
            % X = a*x - b*y + tx ; Y = b*x + a*y + ty
            Aq = [u(:, 1), -u(:, 2), ones(M, 1), zeros(M, 1);
                  u(:, 2),  u(:, 1), zeros(M, 1), ones(M, 1)];
            q = Aq \ [X(:, 1); X(:, 2)];
            H = [q(1), -q(2), q(3); q(2), q(1), q(4); 0 0 1];
        case 'translation'
            H = [eye(2), mean(X - u, 1)'; 0 0 1];
    end

end

function H = normalizeH(H)
    % NORMALIZEH Scale a homography so that H(3,3) = 1.
    %   H = normalizeH(H) leaves H unchanged when H(3,3) is close to zero.
    %
    % Inputs
    %   H - 3x3 homography
    %
    % Outputs
    %   H - scaled 3x3 homography

    arguments
        H (3, 3) double
    end

    if abs(H(3, 3)) > eps
        H = H / H(3, 3);
    end
end

function opts = parseOpts(varargin)
    % PARSEOPTS Parse the name-value options of bundleAdjustmentHFast.
    %   opts = parseOpts('Name', Value, ...)
    %   Names are not case sensitive. Unknown names raise an error; 'RegProj',
    %   'RegDet' and 'UseLSQ' are accepted and ignored.
    %
    % Inputs
    %   varargin - name-value pairs, see bundleAdjustmentHFast
    %
    % Outputs
    %   opts - struct with one field per option

    arguments (Repeating)
        varargin
    end

    opts = struct( ...
        'G0', [], ...
        'ImageSizes', [], ...
        'Model', 'projective', ...
        'OneDirection', true, ...
        'Huber', 2, ...
        'MaxIters', 50, ...
        'MaxItersPerStep', 10, ...
        'Incremental', false, ...
        'Lambda', 1e-3, ...
        'PriorSigma', pi / 16, ...
        'FunctionTolerance', 1e-6, ...
        'MaxMatches', Inf, ...
        'SubsampleMode', 'random', ...
        'SubsampleGridBins', [4 4], ...
        'SubsamplePolarBins', [12 5], ...
        'Verbose', false);
    ignored = {'RegProj', 'RegDet', 'UseLSQ'};

    if mod(numel(varargin), 2) ~= 0
        error('bundleAdjustmentHFast:args', 'Name/Value arguments expected.');
    end

    names = fieldnames(opts);

    for k = 1:2:numel(varargin)
        name = varargin{k};
        hit = strcmpi(names, name);

        if any(hit)
            opts.(names{hit}) = varargin{k + 1};
        elseif ~any(strcmpi(ignored, name))
            error('bundleAdjustmentHFast:option', 'Unknown option ''%s''.', name);
        end

    end

    opts.Model = lower(char(opts.Model));
    opts.OneDirection = logical(opts.OneDirection);
    opts.Incremental = logical(opts.Incremental);
    opts.Verbose = logical(opts.Verbose);
end

% ======================================================================
% Match subsampling (seeded by the image indices, so runs are repeatable)
% ======================================================================
function [uiOut, ujOut, idx] = subsampleMatches( ...
        Ui, Uj, imgI, imgJ, sizeI, opts)
    % SUBSAMPLEMATCHES Cap the number of matches of one image pair.
    %   [uiOut, ujOut, idx] = subsampleMatches(Ui, Uj, imgI, imgJ, sizeI, opts)
    %   keeps at most opts.MaxMatches matches. The selection is seeded from the
    %   image indices, so repeated runs on the same pair keep the same subset.
    %
    % Inputs
    %   Ui, Uj       - Mx2 matched points [x y] in images i and j (pixels)
    %   imgI, imgJ   - image indices, used as the random seed
    %   sizeI        - [height width] of image i
    %   opts         - struct with fields MaxMatches, SubsampleMode ('random' |
    %                  'grid' | 'polar'), SubsampleGridBins and
    %                  SubsamplePolarBins
    %
    % Outputs
    %   uiOut, ujOut - Kx2 retained points
    %   idx          - indices of the K retained matches
    arguments
        Ui (:, 2) double {mustBeFinite}
        Uj (:, 2) double {mustBeFinite}
        imgI (1, 1) double {mustBeInteger, mustBePositive}
        imgJ (1, 1) double {mustBeInteger, mustBePositive}
        sizeI (1, 2) double {mustBeFinite}
        opts struct
    end

    M = size(Ui, 1);
    cap = opts.MaxMatches;

    if M <= cap
        uiOut = Ui; ujOut = Uj; idx = (1:M)'; return;
    end

    switch lower(opts.SubsampleMode)
        case 'random'
            idx = randPermutationPair(M, cap, imgI, imgJ);

        case 'grid'
            bins = opts.SubsampleGridBins; % [rows cols]
            idx = gridStratified(Ui, sizeI, cap, bins, imgI, imgJ);

        case 'polar'
            bins = opts.SubsamplePolarBins; % [nAngles nRadii]
            idx = polarStratified(Ui, sizeI, cap, bins, imgI, imgJ);

        otherwise
            idx = randPermutationPair(M, cap, imgI, imgJ);
    end

    uiOut = Ui(idx, :);
    ujOut = Uj(idx, :);
end

function idx = randPermutationPair(M, kCap, imgI, imgJ)
    % RANDPERMUTATIONPAIR Random subset of matches, repeatable per image pair.
    %   idx = randPermutationPair(M, kCap, imgI, imgJ)
    %
    % Inputs
    %   M          - number of matches
    %   kCap       - number of matches to select (<= M)
    %   imgI, imgJ - image indices, used as the random seed
    %
    % Outputs
    %   idx - 1xkCap indices into 1:M, without repeats
    arguments
        M (1, 1) double {mustBeInteger, mustBeNonnegative}
        kCap (1, 1) double {mustBeInteger, mustBeNonnegative}
        imgI (1, 1) double {mustBeInteger}
        imgJ (1, 1) double {mustBeInteger}
    end

    % Stable hash from image indices
    seed = mod(uint32(1664525) * uint32(imgI) + ...
        uint32(1013904223) * uint32(imgJ), uint32(2 ^ 31 - 1));
    if seed == 0, seed = uint32(1); end

    try
        rs = RandStream('threefry', 'Seed', double(seed));
        idx = randperm(rs, M, kCap);
    catch
        rs = RandStream('mt19937ar', 'Seed', double(seed));
        idx = randperm(rs, M, kCap);
    end

end

function idx = gridStratified(Ui, sizeI, kCap, bins, imgI, imgJ)
    % GRIDSTRATIFIED Spatially balanced subset of points on an image grid.
    %   idx = gridStratified(Ui, sizeI, kCap, bins, imgI, imgJ)
    %   Divides the image into a regular grid and samples each cell in
    %   proportion to its number of points (at least one per occupied cell).
    %
    % Inputs
    %   Ui         - Mx2 points [x y] in pixels
    %   sizeI      - [height width] of the image
    %   kCap       - maximum number of points to keep in total
    %   bins       - [rows cols] of the grid
    %   imgI, imgJ - image indices, used as the random seed
    %
    % Outputs
    %   idx - Kx1 indices into the rows of Ui, K <= kCap
    arguments
        Ui (:, 2) double {mustBeFinite}
        sizeI (1, 2) double {mustBeFinite}
        kCap (1, 1) double {mustBeInteger, mustBeNonnegative}
        bins (1, 2) double {mustBeInteger, mustBePositive}
        imgI (1, 1) double {mustBeInteger}
        imgJ (1, 1) double {mustBeInteger}
    end

    rows = max(1, bins(1)); cols = max(1, bins(2));
    H = sizeI(1); W = sizeI(2);

    % Bin assignment (same as before)
    rbin = min(rows, max(1, ceil(Ui(:, 2) * rows / H)));
    cbin = min(cols, max(1, ceil(Ui(:, 1) * cols / W)));
    binId = (rbin - 1) * cols + cbin;

    nBins = rows * cols;
    counts = accumarray(binId, 1, [nBins, 1], @sum, 0);
    nonEmpty = find(counts > 0);

    % Quota distribution (same logic)
    q = zeros(nBins, 1);

    if ~isempty(nonEmpty)
        prop = counts(nonEmpty) / sum(counts(nonEmpty));
        q(nonEmpty) = max(1, round(prop * kCap));
        over = sum(q) - kCap;

        if over > 0
            [~, ord] = sort(q(nonEmpty), 'descend');
            t = nonEmpty(ord); k = 1;

            while over > 0 && k <= numel(t)
                if q(t(k)) > 1, q(t(k)) = q(t(k)) - 1; over = over - 1; end
                k = k + 1;
            end

        elseif over < 0
            [~, ord] = sort(counts(nonEmpty), 'descend');
            t = nonEmpty(ord); add = -over; k = 1;

            while add > 0 && k <= numel(t)
                q(t(k)) = q(t(k)) + 1; add = add - 1; k = k + 1;
            end

        end

    end

    % Sample per bin with deterministic seed
    idx = zeros(0, 1);

    for b = 1:nBins
        if q(b) == 0, continue; end
        members = find(binId == b);

        if numel(members) <= q(b)
            idx = [idx; members(:)];
        else
            % Combine pair indices with bin for unique seed
            seed = uint32(2654435761) * uint32(b) + uint32(imgI * 97 + imgJ);

            try
                rs = RandStream('threefry', 'Seed', double(bitand(seed, 2 ^ 31 - 1)));
            catch
                rs = RandStream('mt19937ar', 'Seed', double(bitand(seed, 2 ^ 31 - 1)));
            end

            pick = members(randperm(rs, numel(members), q(b)));
            idx = [idx; pick(:)];
        end

    end

    if numel(idx) > kCap, idx = idx(1:kCap); end
end

function idx = polarStratified(Ui, sizeI, kCap, bins, imgI, imgJ)
    % POLARSTRATIFIED Spatially balanced subset of points on a polar grid.
    %   idx = polarStratified(Ui, sizeI, kCap, bins, imgI, imgJ)
    %   Divides the image into angle x radius bins around its center and samples
    %   each bin in proportion to its number of points (at least one per
    %   occupied bin).
    %
    % Inputs
    %   Ui         - Mx2 points [x y] in pixels
    %   sizeI      - [height width] of the image
    %   kCap       - maximum number of points to keep in total
    %   bins       - [nAngles nRadii] of the polar grid
    %   imgI, imgJ - image indices, used as the random seed
    %
    % Outputs
    %   idx - Kx1 indices into the rows of Ui, K <= kCap
    arguments
        Ui (:, 2) double {mustBeFinite}
        sizeI (1, 2) double {mustBeFinite}
        kCap (1, 1) double {mustBeInteger, mustBeNonnegative}
        bins (1, 2) double {mustBeInteger, mustBePositive}
        imgI (1, 1) double {mustBeInteger}
        imgJ (1, 1) double {mustBeInteger}
    end

    % Number of bins
    nA = max(1, bins(1)); nR = max(1, bins(2));

    % Use image center (no K matrix needed)
    cx = sizeI(2) / 2;
    cy = sizeI(1) / 2;

    d = Ui - [cx, cy];
    ang = atan2(d(:, 2), d(:, 1));
    ang = mod(ang, 2 * pi);
    rad = hypot(d(:, 1), d(:, 2));
    rmax = hypot(max(cx, sizeI(2) - cx), max(cy, sizeI(1) - cy));
    rnorm = min(1, rad / max(rmax, eps));

    abin = min(nA, max(1, floor(ang / (2 * pi / nA)) + 1));
    rbin = min(nR, max(1, floor(rnorm * nR) + 1));
    binId = (abin - 1) * nR + rbin;
    nBins = nA * nR;

    counts = accumarray(binId, 1, [nBins, 1], @sum, 0);
    nonEmpty = find(counts > 0);

    % Quota (same as grid)
    q = zeros(nBins, 1);

    if ~isempty(nonEmpty)
        prop = counts(nonEmpty) / sum(counts(nonEmpty));
        q(nonEmpty) = max(1, round(prop * kCap));
        over = sum(q) - kCap;

        if over > 0
            [~, ord] = sort(q(nonEmpty), 'descend');
            t = nonEmpty(ord); k = 1;

            while over > 0 && k <= numel(t)
                if q(t(k)) > 1, q(t(k)) = q(t(k)) - 1; over = over - 1; end
                k = k + 1;
            end

        elseif over < 0
            [~, ord] = sort(counts(nonEmpty), 'descend');
            t = nonEmpty(ord); add = -over; k = 1;

            while add > 0 && k <= numel(t)
                q(t(k)) = q(t(k)) + 1; add = add - 1; k = k + 1;
            end

        end

    end

    idx = zeros(0, 1);

    for b = 1:nBins
        if q(b) == 0, continue; end
        members = find(binId == b);

        if numel(members) <= q(b)
            idx = [idx; members(:)];
        else
            seed = uint32(2166136261) * uint32(b) + uint32(imgI * 89 + imgJ);

            try
                rs = RandStream('threefry', 'Seed', double(bitand(seed, 2 ^ 31 - 1)));
            catch
                rs = RandStream('mt19937ar', 'Seed', double(bitand(seed, 2 ^ 31 - 1)));
            end

            pick = members(randperm(rs, numel(members), q(b)));
            idx = [idx; pick(:)];
        end

    end

    if numel(idx) > kCap, idx = idx(1:kCap); end
end
