function [panorama, rgbAnnotation, mode] = renderPanorama(input, images, imgSize, cameras, mode, refIdx, opts)
    % RENDERPANORAMA Render a panorama in the chosen projection with optional blending.
    %   [panorama, rgbAnnotation, mode] = renderPanorama(input, images, imgSize, cameras, mode, refIdx, opts)
    %   composes the set of input images onto a common panorama surface using the
    %   provided camera intrinsics/extrinsics. Supports multiple projection modes and
    %   blending strategies, with optional GPU acceleration and tiling for memory.
    %
    %   Inputs
    %   - images  : 1xN or Nx1 cell array of RGB images (uint8 or single).
    %   - imgSize : 1xN or Nx1 array of [height, width, channels] for each image.
    %   - cameras : 1xN or Nx1 struct array with fields R (3x3 world->cam) and K (3x3).
    %   - mode    : 'cylindrical' | 'spherical' | 'equirectangular' | 'planar' |
    %               'perspective' | 'stereographic'.
    %   - refIdx : Reference camera index (positive integer). Used to set planar frame
    %               and default panorama focal length.
    %   - opts    : Options struct (fields documented inline below) controlling focal
    %               length, resolution, tiling, GPU, blending, and annotations.
    %
    %   Outputs
    %   - panorama      : Rendered panorama image as uint8 [H x W x 3].
    %   - rgbAnnotation : Optional annotated panorama (only when enabled in opts),
    %                     else empty [].
    %   - mode          : Projection that was rendered. Differs from the input mode
    %                     when a planar panorama of 180 deg or more was switched to
    %                     'cylindrical' (opts.planarWideAction).
    %
    %   Notes
    %   - For 'spherical' and 'equirectangular', the mapping is identical here.
    %   - 'stereographic' produces a fisheye-like projection centered on the reference view.
    %   - Use tiling and GPU options for large panoramas to control memory usage.
    %
    %   See also gainCompensationRKf, gainCompensationH, multiBandBlending, gpuArray, gather

    arguments
        input (1, 1) struct
        images cell
        imgSize (:, 3) {mustBeNumeric, mustBeFinite, mustBePositive}
        cameras struct
        mode {mustBeTextScalar}
        refIdx (1, 1) {mustBeNumeric, mustBeFinite, mustBePositive}
        opts (1, 1) struct = struct()
    end

    if nargin < 5, opts = struct(); end
    if ~isfield(opts, 'fPan'), opts.fPan = cameras(refIdx).K(1, 1); end % Seed focal length
    if ~isfield(opts, 'resScale'), opts.resScale = 1.0; end % Resolution scale factor
    if ~isfield(opts, 'anglePower'), opts.anglePower = 1; end % View-angle weight power
    if ~isfield(opts, 'cropBorder'), opts.cropBorder = true; end % Crop black border
    if ~isfield(opts, 'margin'), opts.margin = 0.01; end % Margin fraction on bounds
    if ~isfield(opts, 'useGPU'), opts.useGPU = true; end % Use GPU if available
    if ~isfield(opts, 'parfor'), opts.parfor = true; end % Use parfor for tiling
    if ~isfield(opts, 'tile'), opts.tile = []; end % [tileH tileW] or []
    if ~isfield(opts, 'maxMegapixel'), opts.maxMegapixel = 50; end % cap total pixels (e.g., 50 MP)
    if ~isfield(opts, 'robustPct'), opts.robustPct = [1 99]; end % percentile clip for planar bounds
    if ~isfield(opts, 'uvAbsCap'), opts.uvAbsCap = 8.0; end % |u|,|v| max in plane units (≈ FOV clamp)
    if ~isfield(opts, 'pixelPad'), opts.pixelPad = 24; end % extra border in **pixels** on panorama plane
    if ~isfield(opts, 'autoRef'), opts.autoRef = true; end % auto-pick best stereographic refIdx (planar: see planarView)
    if ~isfield(opts, 'planarView'), opts.planarView = 'center'; end % planar view direction: 'center' (middle of the
    % panorama) | 'minCanvas' (camera with the smallest canvas) | 'reference' (camera refIdx)
    if ~isfield(opts, 'planarVertStretch'), opts.planarVertStretch = 1.2; end % planar height limit, relative to the
    % undistorted scene height (crops the flared corners of wide panoramas); Inf keeps everything
    if ~isfield(opts, 'planarWideAction'), opts.planarWideAction = 'cylindrical'; end % planar mode at 180 deg or more:
    % 'cylindrical' (warn and switch) | 'warn' (warn only)
    if ~isfield(opts, 'canvasColor'), opts.canvasColor = 'black'; end % 'black' | 'white'
    if ~isfield(opts, 'gainCompensation'), opts.gainCompensation = true; end % Gain compensation on/off
    if ~isfield(opts, 'sigmaN'), opts.sigmaN = 10.0; end % Noise stddev for gain comp.
    if ~isfield(opts, 'sigmag'), opts.sigmag = 0.1; end % Gain stddev for gain comp.
    if ~isfield(opts, 'blending'), opts.blending = 'multiband'; end % 'none' | 'linear' | 'multiband'
    if ~isfield(opts, 'overlapStride'), opts.overlapStride = 4; end % stride on panorama grid for overlap sampling
    if ~isfield(opts, 'pyrLevels'), opts.pyrLevels = 3; end % for multiband
    if ~isfield(opts, 'composeNonePolicy'), opts.composeNonePolicy = 'last'; end % pixel overwrite policy
    % 'last' | 'first' | 'maxangle'
    % "last" (default): later images overwrite earlier ones
    % "first": first valid source wins; later images don't overwrite filled pixels.
    % "maxangle": pick the single camera with the largest view-angle weight (still no blending; weight only decides which source wins).
    if ~isfield(opts, 'showPanoramaImgsNums'), opts.showPanoramaImgsNums = false; end % show image nums on pano
    if ~isfield(opts, 'showCropBoundingBox'), opts.showCropBoundingBox = false; end % show crop box on pano
    if ~isfield(opts, 'blendDevice'), opts.blendDevice = 'auto'; end % 'gpu' | 'cpu' | 'auto'
    if ~isfield(opts, 'tileMin'), opts.tileMin = [512 768]; end % lower bound for tiling
    if ~isfield(opts, 'gpuMemFrac'), opts.gpuMemFrac = 0.5; end % keep peak <55 % free memory

    % Get the number of images;
    numImages = numel(images);
    panorama = []; rgbAnnotation = [];

    % Check if the panorama has translation
    if cameras(1).isPlanar
        [panorama, rgbAnnotation] = pureNonRotationalPanoramas(images, cameras, numImages, opts);
        return
    end

    % ---- A plane cannot show a panorama of 180 deg or more ----
    planarView = lower(validatestring(opts.planarView, {'center', 'minCanvas', 'reference'}, ...
        'renderPanorama', 'opts.planarView'));
    spanDeg = 0;

    if ismember(lower(mode), {'planar', 'perspective'})
        [isWide, spanDeg] = exceedsPlane(cameras, imgSize);

        if isWide && strcmpi(opts.planarWideAction, 'cylindrical')
            warning('renderPanorama:PlanarTooWide', ...
                ['Panorama spans %.0f deg horizontally; a planar projection must stay below 180 deg. ', ...
                 'Rendering cylindrical instead.'], spanDeg);
            mode = 'cylindrical';
        elseif isWide
            warning('renderPanorama:PlanarTooWide', ...
                ['Panorama spans %.0f deg horizontally; a planar projection must stay below 180 deg. ', ...
                 'Parts of the scene will be missing.'], spanDeg);
        end

    end

    % ---- Auto-pick best refIdx by minimizing canvas area ----
    % 'center' needs it only as fallback: 180 deg or more has no centered view
    isPlanarView = ismember(lower(mode), {'planar', 'perspective'});
    searchPlanar = isPlanarView && (strcmp(planarView, 'mincanvas') || ...
        (strcmp(planarView, 'center') && spanDeg >= 180));

    if searchPlanar || (strcmpi(mode, 'stereographic') && opts.autoRef)
        bestArea = inf; bestIdx = refIdx;

        for ii = 1:numImages
            Rrefi = cameras(ii).R;

            if strcmpi(mode, 'stereographic')
                [aMin, aMax, bMin, bMax] = stereographicBounds( ...
                    cameras, imgSize, Rrefi, opts.robustPct, opts.uvAbsCap);
                maxExtent = max([abs(aMin), abs(aMax), abs(bMin), abs(bMax)]);
                % apply same growth pattern
                maxExtent = maxExtent * (1 + 2 * opts.margin) + opts.pixelPad / opts.fPan;
                Wi = max(1, ceil(2 * opts.fPan * maxExtent * opts.resScale));
                Hi = Wi; % square
                areai = double(Wi) * double(Hi);
            else
                [uMin, uMax, vMin, vMax] = planarBounds( ...
                    cameras, imgSize, Rrefi, opts.robustPct, opts.uvAbsCap);

                % apply same growth as in planar case
                du = uMax - uMin; dv = vMax - vMin;
                uMin2 = uMin - opts.margin * du - opts.pixelPad / opts.fPan;
                uMax2 = uMax + opts.margin * du + opts.pixelPad / opts.fPan;
                vMin2 = vMin - opts.margin * dv - opts.pixelPad / opts.fPan;
                vMax2 = vMax + opts.margin * dv + opts.pixelPad / opts.fPan;

                Wi = max(1, ceil(opts.fPan * (uMax2 - uMin2) * opts.resScale));
                Hi = max(1, ceil(opts.fPan * (vMax2 - vMin2) * opts.resScale));
                areai = double(Wi) * double(Hi);
            end

            if areai < bestArea
                bestArea = areai; bestIdx = ii;
            end

        end

        refIdx = bestIdx; % use the best reference going forward
    end

    % World->view rotation of the flat projections
    opts.Rref = cameras(refIdx).R;

    if isPlanarView && strcmp(planarView, 'center')
        % Look at the middle of the panorama, not along an existing camera
        opts.Rref = centeredView(cameras, imgSize, opts.Rref);
    end

    % Cut wrap-around canvases inside an empty azimuth gap, not through an image
    if ismember(lower(mode), {'cylindrical', 'spherical', 'equirectangular'})
        cameras = moveSeamToGap(cameras, imgSize);
    end

    % -------- 1) Bounds on chosen surface (using R' = c2w) --------
    switch lower(mode)
        case 'cylindrical'
            [thetaMin, thetaMax, heightMin, heightMax] = cylindricalBounds(cameras, imgSize);
            dh = heightMax - heightMin;
            [thetaMin, thetaMax] = padAzimuth(thetaMin, thetaMax, opts.margin);
            heightMin = heightMin - opts.margin * dh; heightMax = heightMax + opts.margin * dh;

            W = max(1, ceil(opts.fPan * (thetaMax - thetaMin) * opts.resScale));
            H = max(1, ceil(opts.fPan * (heightMax - heightMin) * opts.resScale));

            th0 = thetaMin; h0 = heightMin;

        case 'spherical'
            [thetaMin, thetaMax, phiMin, phiMax] = sphericalBounds(cameras, imgSize);
            dp = phiMax - phiMin;
            [thetaMin, thetaMax] = padAzimuth(thetaMin, thetaMax, opts.margin);
            phiMin = phiMin - opts.margin * dp; phiMax = phiMax + opts.margin * dp;

            W = max(1, ceil(opts.fPan * (thetaMax - thetaMin) * opts.resScale));
            H = max(1, ceil(opts.fPan * (phiMax - phiMin) * opts.resScale));

            th0 = thetaMin; ph0 = phiMin;

        case {'planar', 'perspective'}
            % Tight bounds on the reference image plane (z_ref = +1)
            [uMin, uMax, vMin, vMax] = planarBounds( ...
                cameras, imgSize, opts.Rref, opts.robustPct, opts.uvAbsCap);

            % v = h / cos(theta): the corners of a wide panorama flare out far
            % beyond the scene height h, so limit v to a multiple of h
            if isfinite(opts.planarVertStretch)
                [hMin, hMax] = viewHeight(cameras, imgSize, opts.Rref);
                hMid = (hMin + hMax) / 2;
                hHalf = opts.planarVertStretch * (hMax - hMin) / 2;
                vMin = max(vMin, hMid - hHalf); vMax = min(vMax, hMid + hHalf);
            end

            du = uMax - uMin; dv = vMax - vMin;
            uMin = uMin - opts.margin * du; uMax = uMax + opts.margin * du;
            vMin = vMin - opts.margin * dv; vMax = vMax + opts.margin * dv;

            % --- add small padding in pixel units on the panorama plane ---
            uMin = uMin - opts.pixelPad / opts.fPan;
            uMax = uMax + opts.pixelPad / opts.fPan;
            vMin = vMin - opts.pixelPad / opts.fPan;
            vMax = vMax + opts.pixelPad / opts.fPan;

            W = max(1, ceil(opts.fPan * (uMax - uMin) * opts.resScale));
            H = max(1, ceil(opts.fPan * (vMax - vMin) * opts.resScale));

            % --- global pixel cap (auto downscale if needed) ---
            maxPixel = round(opts.maxMegapixel * 1e6);
            HWest = double(H) * double(W);

            if HWest > maxPixel
                s = sqrt(maxPixel / HWest); % uniform scale on both axes
                opts.resScale = opts.resScale * s;
                W = max(1, ceil(opts.fPan * (uMax - uMin) * opts.resScale));
                H = max(1, ceil(opts.fPan * (vMax - vMin) * opts.resScale));
            end

            u0 = uMin; v0 = vMin; % lower-left in plane coords

        case {'equirectangular'} % alias of spherical
            [thetaMin, thetaMax, phiMin, phiMax] = sphericalBounds(cameras, imgSize);
            dp = phiMax - phiMin;
            [thetaMin, thetaMax] = padAzimuth(thetaMin, thetaMax, opts.margin);
            phiMin = phiMin - opts.margin * dp; phiMax = phiMax + opts.margin * dp;

            W = max(1, ceil(opts.fPan * (thetaMax - thetaMin) * opts.resScale));
            H = max(1, ceil(opts.fPan * (phiMax - phiMin) * opts.resScale));

            th0 = thetaMin; ph0 = phiMin;

        case 'stereographic'
            % Bounds on the stereographic plane (relative to the reference camera)
            Rref = opts.Rref; % world->ref
            [aMin, aMax, bMin, bMax] = stereographicBounds( ...
                cameras, imgSize, Rref, opts.robustPct, opts.uvAbsCap);

            % Force centered, square projection (like PTGui) ===
            maxExtent = max([abs(aMin), abs(aMax), abs(bMin), abs(bMax)]);
            aMin = -maxExtent;
            aMax = maxExtent;
            bMin = -maxExtent;
            bMax = maxExtent;

            da = aMax - aMin; db = bMax - bMin;
            aMin = aMin - opts.margin * da; aMax = aMax + opts.margin * da;
            bMin = bMin - opts.margin * db; bMax = bMax + opts.margin * db;

            % pixel padding in plane units
            aMin = aMin - opts.pixelPad / opts.fPan;
            aMax = aMax + opts.pixelPad / opts.fPan;
            bMin = bMin - opts.pixelPad / opts.fPan;
            bMax = bMax + opts.pixelPad / opts.fPan;

            W = max(1, ceil(opts.fPan * (aMax - aMin) * opts.resScale));
            H = max(1, ceil(opts.fPan * (bMax - bMin) * opts.resScale));

            % global pixel cap (same as planar)
            maxPixel = round(opts.maxMegapixel * 1e6);
            HWest = double(H) * double(W);

            if HWest > maxPixel
                s = sqrt(maxPixel / HWest);
                opts.resScale = opts.resScale * s;
                W = max(1, ceil(opts.fPan * (aMax - aMin) * opts.resScale));
                H = max(1, ceil(opts.fPan * (bMax - bMin) * opts.resScale));
            end

            u0 = aMin; v0 = bMin; % stereographic plane origin (same naming as planar)

        otherwise
            error('mode must be cylindrical, spherical, or planar/perspective');
    end

    % Pixels per plane unit / radian on the final canvas. Without this, a canvas
    % reduced by the pixel cap is cut off instead of scaled down.
    opts.fPan = opts.fPan * opts.resScale;

    % Choose device
    onGPU = opts.useGPU && (gpuDeviceCount > 0);

    % --- Estimate bytes we need ---
    % main float panorama (single) + logical covered + a working tile buffer margin
    bytesPano = double(H) * double(W) * 3 * 4; % single RGB
    bytesCover = double(H) * double(W) * 1; % logical ~1 byte
    bytesMargin = 128e6; % small slack (tune as you like)
    bytesNeeded = bytesPano + bytesCover + bytesMargin;

    % --- Allocate only after we know it fits ---
    try
        panorama = zeros(H, W, 3, 'single'); % ~12 bytes per pixel
        covered = false(H, W); % ~1 byte per pixel

        if onGPU
            panorama = gpuArray(panorama);
            covered = gpuArray(covered);
        end

    catch ME
        warning('renderPanorama:Alloc', ...
            'Skipping panorama (allocation failed): %s', ME.message);
        panorama = [];
        return
    end

    if ~canFit(bytesNeeded, onGPU)
        warning('renderPanorama:TooLarge', ...
            ['Skipping panorama: %dx%d requires ~%.2f GB; not enough %s memory.'], ...
            H, W, bytesNeeded / 1e9, tern(onGPU, 'GPU', 'CPU'));
        return
    end

    % ---------- Simple auto-tiler (mode-aware, streaming-safe) ----------
    if isempty(opts.tile)
        numImages = numel(images);
        % available memory
        if opts.useGPU && gpuDeviceCount > 0
            g = gpuDevice;
            avail = opts.gpuMemFrac * double(g.AvailableMemory); % bytes
        else
            % very rough CPU fallback: assume 6 GB usable (adjust if you like)
            avail = 6e9;
        end

        % bytes per pixel per image (single precision)
        % 'none' ≈ RGB only; 'linear' ≈ RGB + weight; 'multiband' ≈ add 1.33 pyr factor
        switch lower(opts.blending)
            case 'none', bpppi = 4 * (3); pyr = 1.0; % ~12 B/px/img
            case 'linear', bpppi = 4 * (3 + 1); pyr = 1.0; % ~16 B/px/img
            otherwise % 'multiband'
                bpppi = 4 * (3 + 1); pyr = 1.33; % ~21.3 B/px/img
        end

        % Use a safety factor (40% memory) and assume worst-case contributors = N
        bytesPerPix = numImages * bpppi * pyr; % bytes per pano-pixel for this tile
        pixelBudget = max(1, floor(0.4 * avail / bytesPerPix));
        side = floor(sqrt(pixelBudget));

        % clamp to sane bounds and image size
        lo = 512; hi = 2048; % good general-purpose limits
        side = max(lo, min([side, H, W, hi]));
        opts.tile = [side side];
    end

    % Warp weights for all images (for gain compensation and blending)
    srcW = warpWeights(images, numImages);

    if opts.gainCompensation

        switch lower(mode)
            case {'planar', 'perspective', 'stereographic'}
                tic;
                gains = gainCompensationRKf(images, cameras, mode, refIdx, opts, ...
                    H, W, u0, v0, [], [], [], srcW);
                fprintf('Gain compensation planar/stereographic panorama rendering time : %f seconds\n', toc);

            case 'cylindrical'
                tic;
                gains = gainCompensationRKf(images, cameras, mode, refIdx, opts, ...
                    H, W, [], [], th0, h0, [], srcW);
                fprintf('Gain compensation cylindrical panorama rendering time : %f seconds\n', toc);

            case {'spherical', 'equirectangular'}
                tic;
                gains = gainCompensationRKf(images, cameras, mode, refIdx, opts, ...
                    H, W, [], [], th0, [], ph0, srcW);
                fprintf('Gain compensation spherical/equirectangular panorama rendering time : %f seconds\n', toc);

            otherwise
                error('Unsupported mode for gain compensation.');
        end

    else
        gains = ones(numImages, 3, 'single');
    end

    % Get signm and tile sizes
    if ~isfield(opts, 'pyrSigma'), opts.pyrSigma = 1.0; end
    tileH = opts.tile(1); tileW = opts.tile(2);

    % === ACCUMULATION & BLENDING (STREAMING, TILE-FIRST) =======================
    tic;
    % ---------------------- TILE LOOP (streaming) ------------------------------
    % You can parallelize **over tiles** (not over images) if you want:
    % parfor r = 1:tileH:H

    for r = 1:tileH:H
        rr = r:min(r + tileH - 1, H);

        for c = 1:tileW:W
            cc = c:min(c + tileW - 1, W);

            % --- build tile WORLD directions DWt ---
            [xpT, ypT] = meshgrid(single(cc - 1), single(rr - 1));

            switch lower(mode)
                case 'cylindrical'
                    theta = single(th0) + xpT / single(opts.fPan);
                    hline = single(h0) + ypT / single(opts.fPan);
                    dwx = sin(theta); dwy = hline; dwz = cos(theta);

                case {'spherical', 'equirectangular'}
                    theta = single(th0) + xpT / single(opts.fPan);
                    phi = single(ph0) + ypT / single(opts.fPan);
                    cphi = cos(phi); sphi = sin(phi);
                    dwx = cphi .* sin(theta); dwy = sphi; dwz = cphi .* cos(theta);

                case {'planar', 'perspective'}
                    u = single(u0) + xpT / single(opts.fPan);
                    v = single(v0) + ypT / single(opts.fPan);
                    dzRef = ones(size(u), 'like', u);
                    Rref = single(opts.Rref);
                    dwx = Rref(1, 1) .* u + Rref(2, 1) .* v + Rref(3, 1) .* dzRef;
                    dwy = Rref(1, 2) .* u + Rref(2, 2) .* v + Rref(3, 2) .* dzRef;
                    dwz = Rref(1, 3) .* u + Rref(2, 3) .* v + Rref(3, 3) .* dzRef;

                case 'stereographic'
                    a = single(u0) + xpT / single(opts.fPan);
                    b = single(v0) + ypT / single(opts.fPan);
                    r2 = a .* a + b .* b; denom = (1 + r2);
                    dxr = 2 * a ./ denom; dyr = 2 * b ./ denom; dzr = (1 - r2) ./ denom;
                    Rref = single(opts.Rref);
                    dwx = Rref(1, 1) .* dxr + Rref(2, 1) .* dyr + Rref(3, 1) .* dzr;
                    dwy = Rref(1, 2) .* dxr + Rref(2, 2) .* dyr + Rref(3, 2) .* dzr;
                    dwz = Rref(1, 3) .* dxr + Rref(2, 3) .* dyr + Rref(3, 3) .* dzr;
                otherwise
                    error('mode');
            end

            DWt = [dwx(:), dwy(:), dwz(:)];
            nrm = sqrt(sum(DWt .^ 2, 2));
            nrm = max(nrm, 1e-8); % guard
            DWt = DWt ./ nrm; % unit world rays

            if onGPU, DWt = gpuArray(DWt); end

            % --- fuse this tile immediately ---
            [FTile, WsumTile] = fuseTile(rr, cc, DWt, images, cameras, onGPU, srcW, gains, opts);

            % --- write back & coverage ---
            if ~onGPU && isa(FTile, 'gpuArray'), FTile = gather(FTile); end
            panorama(rr, cc, :) = FTile;

            if ~onGPU && isa(WsumTile, 'gpuArray'), WsumTile = gather(WsumTile); end
            covered(rr, cc) = covered(rr, cc) | (WsumTile > 0);

            % CLEANUP after each tile (add this)
            clear DWt FTile WsumTile xpT ypT dwx dwy dwz
        end

    end

    maskVoid = ~covered; % [H x W] logical

    fprintf('Streaming %s blending panorama rendering time : %f seconds\n', opts.blending, toc);
    % === END ACCUMULATION & BLENDING (STREAMING) ===============================

    % Paint the empty pixels to the requested canvas color
    if strcmpi(opts.canvasColor, 'white')
        % expand mask to 3 channels and set to 1.0 (before uint8 conversion)
        panorama(repmat(maskVoid, [1 1 3])) = 1;
    else
        % black canvas is already zero; nothing needed
        % (optional) ensure zeros where void:
        panorama(repmat(maskVoid, [1 1 3])) = 0;
    end

    % Gather & convert
    if onGPU, panorama = gather(panorama); end
    panorama = uint8(max(0, min(255, round(255 * panorama))));

    % -------- 4) Optional crop --------
    cropRectangle = [1 size(panorama, 1) 1 size(panorama, 2)]; % default (no shift)

    if opts.cropBorder
        [panorama, cropRectangle, ~] = cropNonzeroBbox(panorama, opts.canvasColor);
    end

    r1 = cropRectangle(1); c1 = cropRectangle(3); % top and left of the crop
    dx = c1 - 1; dy = r1 - 1; % shift to apply to x/y

    % --- Draw debugging annotations -----------------------------------------
    if opts.showPanoramaImgsNums && opts.showCropBoundingBox
        ws = warning('off', 'all');

        switch lower(mode)
            case {'planar', 'perspective', 'stereographic'}
                [xBoxes, yBoxes, centers] = allWarpedBoxes( ...
                    images, cameras, mode, refIdx, opts, u0, v0, [], [], []);
            case 'cylindrical'
                [xBoxes, yBoxes, centers] = allWarpedBoxes( ...
                    images, cameras, mode, refIdx, opts, [], [], th0, h0, []);
            case {'spherical', 'equirectangular'}
                [xBoxes, yBoxes, centers] = allWarpedBoxes( ...
                    images, cameras, mode, refIdx, opts, [], [], th0, [], ph0);
        end

        % Panorama size AFTER crop
        Hc = size(panorama, 1);
        Wc = size(panorama, 2);

        % A full turn in pixels (the canvas can be narrower, never wider)
        if ismember(lower(mode), {'spherical', 'equirectangular', 'cylindrical'})
            period = 2 * pi * opts.fPan;
        else
            period = inf;
        end

        % Outlines are drawn as open lines, not polygons, so a box that crosses
        % the seam stays open there and closes at the other end of the panorama.
        lineCells = {};
        lineOwner = []; % image index of each line (for color)

        for i = 1:numImages
            % Shift by crop origin (coords were computed before the crop)
            lines = outlineOnCanvas(xBoxes{i} - dx, yBoxes{i} - dy, period, Wc);
            lineCells = [lineCells, lines]; %#ok<AGROW>
            lineOwner = [lineOwner, repmat(i, 1, numel(lines))]; %#ok<AGROW>
        end

        rgbAnnotation = panorama;
        colorMat = brightColors(numImages);

        % Flat projections stretch the canvas far beyond the image size, so
        % their annotations follow the canvas size as well
        if ismember(lower(mode), {'planar', 'perspective', 'stereographic'})
            [lineWidth, fontSize] = annotationSizes(images, opts.resScale, [Hc, Wc]);
        else
            [lineWidth, fontSize] = annotationSizes(images, opts.resScale);
        end

        if ~isempty(lineCells)
            rgbAnnotation = insertShape(rgbAnnotation, 'Line', lineCells, ...
                'Color', colorMat(lineOwner, :), 'LineWidth', lineWidth);
        end

        % Image numbers at the projected image centers, kept on the canvas
        labelPos = centers - [dx dy];

        if isfinite(period)
            labelPos(:, 1) = mod(labelPos(:, 1) - 1, period) + 1;
        end

        hasLabel = all(isfinite(labelPos), 2);
        labelPos(:, 1) = max(1, min(Wc - 2 * fontSize, labelPos(:, 1)));
        labelPos(:, 2) = max(1, min(Hc - 2 * fontSize, labelPos(:, 2)));
        labels = arrayfun(@num2str, 1:numImages, 'uni', 0);

        rgbAnnotation = insertText(rgbAnnotation, labelPos(hasLabel, :), labels(hasLabel), ...
            'FontSize', fontSize, 'BoxColor', 'red', 'TextColor', 'white');

        warning('on', 'all');
    end

    % ========== GPU MEMORY CLEANUP (add before final 'end') ==========
    if onGPU
        % Clear any remaining GPU variables
        clear DWt FTile WsumTile covered

        % Wait for all GPU operations to complete
        wait(gpuDevice);
    end

end

function [lineWidth, fontSize] = annotationSizes(images, resScale, canvasSize)
    %ANNOTATIONSIZES Box line width and label font size for the image resolution.
    %
    %   [lineWidth, fontSize] = annotationSizes(images, resScale, canvasSize)
    %
    % A line width of 2 and a font size of 24 suit images with an 800 pixel long
    % side. Both grow in proportion for larger images, so the annotations look
    % the same with and without input resizing. They never go below 2 and 24.
    % If canvasSize is given, the larger of the image and canvas scales is used,
    % which keeps the annotations readable on strongly stretched canvases.
    %
    % Inputs
    %   images   : cell array of source images.
    %   resScale : (optional) panorama resolution scale factor. Default: 1.
    %   canvasSize : (optional) panorama [height, width] in pixels. Default: []
    %                (image size only).
    %
    % Outputs
    %   lineWidth : line width in pixels for insertShape (integer, >= 2).
    %   fontSize  : font size for insertText (integer, 24 to 200).

    arguments
        images cell {mustBeNonempty}
        resScale (1, 1) {mustBeNumeric, mustBeFinite, mustBePositive} = 1
        canvasSize {mustBeNumeric, mustBeFinite, mustBePositive} = []
    end

    refLongSide = 800; % image long side that suits the base sizes
    refCanvasSide = 1100; % sqrt(canvas area) that suits the base sizes
    baseLineWidth = 2;
    baseFontSize = 24;
    maxFontSize = 200; % upper limit of insertText

    % Median, so that one odd-sized image does not set the scale
    longSides = cellfun(@(I) max(size(I, 1), size(I, 2)), images);
    scale = max(1, median(longSides(:)) * resScale / refLongSide);

    if ~isempty(canvasSize)
        scale = max(scale, sqrt(prod(double(canvasSize))) / refCanvasSide);
    end

    lineWidth = round(baseLineWidth * scale);
    fontSize = min(maxFontSize, round(baseFontSize * scale));
end

function lines = outlineOnCanvas(x, y, period, W)
    %OUTLINEONCANVAS Copies of a projected outline that are visible on the canvas.
    %
    %   lines = outlineOnCanvas(x, y, period, W)
    %
    % On a wrap-around canvas the outline is made continuous across the seam and
    % repeated every full turn. Each copy that reaches the canvas is returned
    % whole; insertShape cuts off the part outside the image, which leaves the
    % box open at the seam instead of closing it with a false vertical edge.
    %
    % Inputs
    %   x, y   : 1xN outline coordinates in pixels. NaN breaks the line.
    %   period : width of a full turn in pixels, inf if the canvas does not wrap.
    %   W      : canvas width in pixels.
    %
    % Output
    %   lines  : 1xM cell array of [x1 y1 x2 y2 ...] vectors for insertShape.

    arguments
        x (1, :) {mustBeNumeric, mustBeReal}
        y (1, :) {mustBeNumeric, mustBeReal}
        period (1, 1) {mustBeNumeric, mustBePositive}
        W (1, 1) {mustBeNumeric, mustBeFinite, mustBePositive}
    end

    lines = {};

    % Runs of finite points
    d = diff([false, isfinite(x) & isfinite(y), false]);
    runStart = find(d == 1); runEnd = find(d == -1) - 1;

    for r = 1:numel(runStart)
        if runEnd(r) == runStart(r), continue; end

        xr = x(runStart(r):runEnd(r));
        yr = y(runStart(r):runEnd(r));
        shifts = 0;

        if isfinite(period)
            xr = unwrap(xr * (2 * pi / period)) * (period / (2 * pi));
            shifts = (ceil((1 - max(xr)) / period):floor((W - min(xr)) / period)) * period;
        end

        for s = shifts
            lines{end + 1} = reshape([xr + s; yr], 1, []); %#ok<AGROW>
        end

    end

end

function colorMat = brightColors(N)
    % BRIGHTCOLORS  Generate N vivid, bright RGB colors (uint8).
    %
    %   colorMat = brightColors(N)
    %   returns an N-by-3 uint8 matrix of saturated, high-intensity colors.
    %
    % Inputs:
    %   N - positive integer number of colors to generate
    %
    % Outputs:
    %   colorMat - N-by-3 uint8 matrix of RGB colors

    arguments
        N (1, 1) {mustBeNumeric, mustBeFinite, mustBePositive}
    end

    % Random base colors
    lineRGB = rand(N, 3);

    % Normalize each row so the maximum channel becomes 1
    maxChannel = max(lineRGB, [], 2);
    maxChannel(maxChannel == 0) = eps; % safety guard

    normalized = lineRGB ./ maxChannel;

    % Scale to RGB 0–255
    colorMat = uint8(255 * normalized);
end

function [panorama, rgbAnnotation] = pureNonRotationalPanoramas(images, cameras, numImages, opts)
    % PURENONROTATIONALPANORAMAS  Render a panorama for pure non-rotational cameras.
    %
    %   [panorama, rgbAnnotation] = pureNonRotationalPanoramas(images, cameras, numImages, opts)
    %
    % Inputs:
    %     images    - cell array of source images
    %     cameras   - struct array of camera data (include H2refined fields)
    %     numImages - scalar number of images
    %     opts      - options struct
    %
    % Outputs:
    %     panorama      - rendered panorama image (uint8)
    %     rgbAnnotation - optional annotated panorama or []

    arguments
        images cell
        cameras struct
        numImages (1, 1) {mustBeNumeric, mustBeFinite, mustBePositive}
        opts (1, 1) struct
    end

    % Initialize the empty panorama and rgbAnnotation
    panorama = []; rgbAnnotation = [];

    % Get homography tforms
    tforms = {cameras(:).H2refined};

    % Set the panorama view limits
    xlim = zeros(numImages, 2);
    ylim = zeros(numImages, 2);

    parfor i = 1:numImages
        h = size(images{i}, 1);
        w = size(images{i}, 2);
        [xlim(i, :), ylim(i, :)] = outputLimitsScratch(tforms{i}, [1, w], [1, h]);
    end

    % Find the minimum and maximum output limits
    xMin = min(xlim(:, 1));
    xMax = max(xlim(:, 2));
    yMin = min(ylim(:, 1));
    yMax = max(ylim(:, 2));

    % Width and height of panorama
    width = round(xMax - xMin);
    height = round(yMax - yMin);

    % Create a 2-D spatial reference object defining the size of the panorama.
    xLimits = [xMin, xMax];
    yLimits = [yMin, yMax];

    if opts.useMATLABImwarp == 1
        panoramaoutputView = imref2d([height, width], xLimits, yLimits);
    else
        panoramaoutputView = imref2dScratch([height, width], xLimits, yLimits);
    end

    % Warp weights for all images (for gain compensation and blending)
    srcWeights = warpWeights(images, numImages);

    % Warp the pure non-rotational images
    [Iw, Ww, xBoxes, yBoxes, centers] = pureNonRotationalImagesToCanvas(images, tforms, ...
        panoramaoutputView, srcWeights, opts);

    % Gain compensation
    tic;

    if opts.gainCompensation
        gains = gainCompensationH(Iw, Ww, opts);
    else
        gains = ones(numImages, 3, 'single');
    end

    fprintf('Gain compensation planar (non-rotational) panorama rendering time : %f seconds\n', toc);

    % Apply gain compensation
    for k = 1:numel(Iw)

        if ~isempty(Iw{k})
            Iw{k} = bsxfun(@times, Iw{k}, reshape(gains(k, :), 1, 1, 3));
        end

    end

    tic;

    switch lower(opts.blending)
        case 'none'
            % Winner-take-all compositing
            Wstack = cat(3, Ww{:});
            [~, idx] = max(Wstack, [], 3);
            Istack = cat(4, Iw{:});
            [H, W, C, numImages] = size(Istack);

            % Create one-hot masks and blend
            masks = reshape(idx == reshape(1:numImages, 1, 1, numImages), H, W, 1, numImages);
            panorama = sum(Istack .* masks, 4);
        case 'linear'
            panorama = linearBlending(Iw, Ww);
        case 'multiband'

            try
                useGPUBlend = parallel.gpu.GPUDevice.isAvailable;
            catch
                useGPUBlend = false;
            end

            panorama = multiBandBlending(Iw, Ww, opts.pyrLevels, useGPUBlend, opts.pyrSigma);
        otherwise
            error('Wrong blening mode.')
    end

    fprintf('Streaming %s blending panorama rendering time : %f seconds\n', opts.blending, toc);

    % Get background mask
    Wstack = cat(3, Ww{:}); % H x W x N
    maskVoid = ~any(Wstack > 0, 3); % H x W

    % Paint the empty pixels to the requested canvas color
    if strcmpi(opts.canvasColor, 'white')
        % expand mask to 3 channels and set to 1.0 (before uint8 conversion)
        panorama(repmat(maskVoid, [1 1 3])) = 1;
    else
        % black canvas is already zero; nothing needed
        % (optional) ensure zeros where void:
        panorama(repmat(maskVoid, [1 1 3])) = 0;
    end

    % Gather & convert
    if isgpuarray(panorama), panorama = gather(panorama); end
    panorama = uint8(max(0, min(255, round(255 * panorama))));

    % --- Draw debugging annotations -----------------------------------------
    if opts.showPanoramaImgsNums && opts.showCropBoundingBox
        % Validate, pack, and draw
        isValid = cellfun(@(x, y) numel(x) == numel(y) && numel(x) >= 3 && ...
            all(isfinite(x)) && all(isfinite(y)), ...
            xBoxes, yBoxes);

        xBoxesV = xBoxes(isValid);
        yBoxesV = yBoxes(isValid);
        centersV = centers(isValid, :);

        polyCells = cellfun(@(x, y) reshape([x(:) y(:)]', 1, []), ...
            xBoxesV, yBoxesV, 'uni', 0);

        % Generate N random colors (each row is [R G B])
        colorMat = brightColors(numImages);
        [lineWidth, fontSize] = annotationSizes(images);

        % Annotation of bounding boxes
        rgbAnnotation = insertShape(panorama, 'Polygon', polyCells, ...
            'Color', colorMat, 'LineWidth', lineWidth);
        labels = arrayfun(@num2str, 1:numel(xBoxesV), 'uni', 0);

        % Annotation of image numbers
        rgbAnnotation = insertText(rgbAnnotation, centersV, labels, ...
            'FontSize', fontSize, 'BoxColor', 'red', 'TextColor', 'white');
    end

    % Clear GPU arrays if used
    clear Iw Ww Wstack
end

function [Iw, Ww, xBoxes, yBoxes, centers] = pureNonRotationalImagesToCanvas(images, tforms, outputView, srcWeights, opts)
    % pureNonRotationalImagesToCanvas  Warp all images to a common canvas.
    %
    %   [Iw, Ww, xBoxes, yBoxes, centers] = pureNonRotationalImagesToCanvas(images, tforms, outputView, srcWeights, opts)
    %
    % Inputs:
    %   images     - cell array of source images
    %   tforms     - cell array of transforms (3x3 matrices or projective types)
    %   outputView - imref2d-like struct/object describing canvas size and limits
    %   srcWeights - (optional) cell array of per-image weight maps
    %   opts       - options struct with fields controlling imwarp fallback and GPU usage
    %
    % Outputs:
    %   Iw      - cell array of warped images (single)
    %   Ww      - cell array of warped weight maps (single)
    %   xBoxes  - cell array of projected polygon X coordinates per image
    %   yBoxes  - cell array of projected polygon Y coordinates per image
    %   centers - Nx2 matrix of centroid positions on the canvas

    arguments
        images cell
        tforms cell
        outputView (1, 1) {mustBeA(outputView, {'imref2d', 'struct'})}
        srcWeights cell
        opts (1, 1) struct
    end

    if nargin < 4
        srcWeights = [];
    end

    numImages = numel(images);
    Iw = cell(numImages, 1);
    Ww = cell(numImages, 1);

    % ---- choose CPU/GPU here ----
    try
        useGPU = parallel.gpu.GPUDevice.isAvailable;
    catch
        useGPU = false;
    end

    % Canvas size (same for all)
    outSize = outputView.ImageSize;
    Hc = outSize(1);
    Wc = outSize(2);
    xBoxes = cell(numImages, 1); yBoxes = cell(numImages, 1); centers = zeros(numImages, 2);

    for k = 1:numImages
        % Get image
        Ik = images{k};

        % Get warped image corners
        [imRows, imCols, ~] = size(Ik);

        imCorners = [1, 1; 1, imCols; imRows, imCols; imRows, 1; 1, 1];
        [x, y] = transformPointsForwardScratch(tforms{k}, imCorners(:, 2), imCorners(:, 1));
        xBoxes{k} = x - outputView.XWorldLimits(1);
        yBoxes{k} = y - outputView.YWorldLimits(1);
        centers(k, :) = [mean(xBoxes{k}), mean(yBoxes{k})];

        % ---- normalize to single [0,1] or single arbitrary ----
        if isa(Ik, 'uint8')
            Ik = single(Ik) / 255;
        else
            Ik = single(Ik);
        end

        % Optional: move to GPU
        if useGPU && ~isa(Ik, 'gpuArray')
            Ik = gpuArray(Ik);
        end

        % ---- warp color with NaN outside ----
        % Get tforms{k} is a plain 3x3 H,
        % assume numeric 3x3 homography
        T = tforms{k};

        if opts.useMATLABImwarp == 1
            Iwk = imwarp(Ik, projtform2d(T), ...
                'OutputView', outputView, ...
                'Interp', 'linear', ...
                'FillValues', 0);
        else
            Iwk = imageWarp(Ik, T, outputView);
        end

        % Ensure size matches canvas (robustness vs rounding)
        if size(Iwk, 1) ~= Hc || size(Iwk, 2) ~= Wc
            Iwk = Iwk(1:Hc, 1:Wc, :);
        end

        % ---- build / warp weight map ----
        if ~isempty(srcWeights)
            % User-provided source-domain weight
            Ws = srcWeights{k};
            Ws = single(Ws);

            if useGPU && ~isa(Ws, 'gpuArray')
                Ws = gpuArray(Ws);
            end

            if opts.useMATLABImwarp == 1
                Wk = imwarp(Ws, projtform2d(T), ...
                    'OutputView', outputView, ...
                    'Interp', 'linear', ...
                    'FillValues', 0);
            else
                Wk = imageWarp(Ws, T, outputView);
            end

        else
            % Simple coverage mask: warp ones
            [h, w, ~] = size(images{k});
            onesSrc = ones(h, w, 'like', Ik(:, :, 1)); % HxW, same type as Ik

            if useGPU && ~isa(onesSrc, 'gpuArray')
                onesSrc = gpuArray(onesSrc);
            end

            if opts.useMATLABImwarp == 1
                Wk = imwarp(onesSrc, projtform2d(T), ...
                    'OutputView', outputView, ...
                    'Interp', 'linear', ...
                    'FillValues', 0);
            else
                Wk = imageWarp(onesSrc, T, outputView);
            end

        end

        % Clamp to [0,1] and force single
        Wk = single(max(0, min(1, Wk)));

        % ---- store results (gather back to CPU to keep rest of pipeline simple) ----
        Iw{k} = Iwk;
        Ww{k} = Wk;
    end

end

% Per-blending-mode tile worker -------------------------------------------
function [FTile, WsumTile] = fuseTile(rr, cc, DWt, images, cameras, onGPU, srcW, gains, opts)
    % FUSETILE Fuse a panorama tile using the selected blending strategy.
    %   [FTile, WsumTile] = fuseTile(rr, cc, DWt, images, cameras, onGPU, srcW, gains, opts)
    %   computes the blended RGB tile and a coverage indicator for the region
    %   specified by rr (rows) and cc (cols) using the world direction vectors DWt.
    %
    %   FTile is [ht x wt x 3] single; WsumTile indicates coverage.
    %
    % Inputs:
    %   rr      - vector of row indices for this tile (1-based)
    %   cc      - vector of column indices for this tile (1-based)
    %   DWt     - T×3 array of unit world direction vectors for each pano pixel
    %   images  - cell array of source images
    %   cameras - struct array of camera intrinsics/extrinsics
    %   onGPU   - logical flag indicating GPU usage
    %   srcW    - cell array of per-image source weight maps
    %   gains   - N×3 array of per-image RGB gains
    %   opts    - options struct controlling blending and policies
    %
    % Outputs:
    %   FTile    - ht×wt×3 single RGB tile (blended)
    %   WsumTile - ht×wt single coverage / accumulated weight map

    arguments
        rr (:, 1) {mustBeNumeric, mustBeFinite, mustBePositive}
        cc (:, 1) {mustBeNumeric, mustBeFinite, mustBePositive}
        DWt (:, 3) {mustBeNumeric}
        images cell
        cameras struct
        onGPU (1, 1) logical
        srcW cell
        gains (:, 3) {mustBeNumeric}
        opts (1, 1) struct
    end

    N = numel(images);
    ht = numel(rr); wt = numel(cc);

    switch lower(opts.blending)
        case 'none'
            % For 'none', we implement policies streaming:
            %  - 'last'    : later images overwrite earlier ones
            %  - 'first'   : first valid wins
            %  - 'maxangle': select by largest angle weight
            outTile = zeros(ht, numel(cc), 3, 'single');
            fillTile = false(ht, numel(cc));

            if strcmpi(opts.composeNonePolicy, 'maxangle')
                bestW = zeros(ht, numel(cc), 'single');
            end

            for iImg = 1:N
                [Si, Mi, Wang] = sampleOneTile(images{iImg}, cameras(iImg), ...
                    DWt, ht, wt, onGPU, ...
                    opts.anglePower, srcW{iImg}, gains(iImg, :));
                Simg = reshape(Si, [ht wt 3]);
                Mimg = reshape(Mi, [ht wt]);

                assert(isequal(size(Simg), [ht wt 3]));
                assert(isequal(size(Mimg), [ht wt]));

                switch lower(opts.composeNonePolicy)
                    case 'last'
                        mask2d = Mimg;
                        m3 = repmat(mask2d, [1 1 3]); % [ht x wt x 3]
                        outTile(m3) = Simg(m3); % write all 3 channels
                        fillTile = fillTile | mask2d;

                    case 'first'
                        mask2d = Mimg & ~fillTile;
                        m3 = repmat(mask2d, [1 1 3]);
                        outTile(m3) = Simg(m3);
                        fillTile(mask2d) = true;

                    case 'maxangle'
                        Wimg = reshape(Wang, [ht wt]);
                        assert(isequal(size(Wimg), [ht wt]));
                        upd2d = Mimg & (Wimg > bestW);
                        upd3 = repmat(upd2d, [1 1 3]);
                        outTile(upd3) = Simg(upd3);
                        bestW(upd2d) = Wimg(upd2d);
                        fillTile(upd2d) = true;
                    otherwise
                        error('composeNonePolicy must be ''last'',''first'' or ''maxangle''.');
                end

            end

            FTile = outTile;
            WsumTile = single(fillTile); % only used for coverage

        case 'linear'
            ht = numel(rr); wt = numel(cc);

            if onGPU
                accumTile = gpuArray.zeros(ht, wt, 3, 'single');
                wsumTile = gpuArray.zeros(ht, wt, 1, 'single');
            else
                accumTile = zeros(ht, wt, 3, 'single');
                wsumTile = zeros(ht, wt, 1, 'single');
            end

            anyValid = false(ht, wt);
            bestW = zeros(ht, wt, 'single');
            bestRGB = zeros(ht, wt, 3, 'single');

            for iImg = 1:N
                [Si, Mi, Wang, Wf] = sampleOneTile(images{iImg}, cameras(iImg), ...
                    DWt, ht, wt, onGPU, ...
                    opts.anglePower, srcW{iImg}, gains(iImg, :));
                if ~any(Mi), continue; end

                % safe feather (clamp to [eps,1])
                Wf(~isfinite(Wf)) = 0;
                Wf = max(Wf, single(1e-4));

                wVec = Wang .* Wf; wVec(~Mi) = 0;

                Simg = reshape(Si, [ht wt 3]);
                Wimg = reshape(wVec, [ht wt]);
                Mimg = reshape(Mi, [ht wt]);

                accumTile = accumTile + bsxfun(@times, Simg, Wimg);
                wsumTile = wsumTile + Wimg;

                anyValid = anyValid | Mimg; % << NEW

                better = Mimg & (Wimg > bestW);

                if any(better, 'all')
                    bestW(better) = Wimg(better);
                    b3 = repmat(better, [1 1 3]);
                    bestRGB(b3) = Simg(b3);
                end

            end

            FTile = zeros(ht, wt, 3, 'single');
            z = (wsumTile > 1e-12);

            if any(z, 'all')
                wsafe = wsumTile; wsafe(~z) = 1;
                FTile = bsxfun(@rdivide, accumTile, wsafe);
            end

            needFallback = ~z & anyValid; % << per-pixel fallback

            if any(needFallback, 'all')
                nf3 = repmat(needFallback, [1 1 3]);
                FTile(nf3) = bestRGB(nf3);
            end

            FTile = gather(FTile);
            WsumTile = gather(wsumTile);

        case 'multiband'
            ht = numel(rr); wt = numel(cc);
            Ci = {}; Wc = {};
            anyValid = false(ht, wt);

            for iImg = 1:N
                [Si, Mi, Wang, Wf] = sampleOneTile(images{iImg}, cameras(iImg), ...
                    DWt, ht, wt, onGPU, ...
                    opts.anglePower, srcW{iImg}, gains(iImg, :));
                if ~any(Mi), continue; end

                % same safe weight as linear
                wVec = Wang .* Wf; wVec(~Mi) = 0;

                Simg = reshape(Si, [ht wt 3]);
                Wimg = reshape(wVec, [ht wt]);

                Ci{end + 1} = Simg; %#ok<AGROW>
                Wc{end + 1} = Wimg; %#ok<AGROW>
                anyValid = anyValid | (Wimg > 0);
            end

            if isempty(Ci)
                FTile = zeros(ht, wt, 3, 'single');
                WsumTile = zeros(ht, wt, 'single');
                return;
            end

            % Normalize masks to sum~1 (avoid division by 0 outside contributors)
            sumW = zeros(ht, wt, 'like', Wc{1});
            for k = 1:numel(Wc), sumW = sumW + Wc{k}; end
            sumWnz = sumW > 1e-8;
            invSum = zeros(ht, wt, 'like', sumW);
            invSum(sumWnz) = 1 ./ sumW(sumWnz);

            for k = 1:numel(Wc)
                Wc{k} = Wc{k} .* invSum; % now \sum_k Wc{k} ≈ 1 where there are contributors
            end

            % Device choice (as you had)
            useGPUBlend = onGPU;
            if strcmpi(opts.blendDevice, 'cpu'), useGPUBlend = false; end

            if strcmpi(opts.blendDevice, 'auto') && onGPU
                g = gpuDevice; Ktile = numel(Ci);
                needBytes = 4 * 1.33 * Ktile * ht * wt * 4;
                if needBytes > 0.45 * g.AvailableMemory, useGPUBlend = false; end
            end

            if ~useGPUBlend

                for k = 1:numel(Ci)
                    if isa(Ci{k}, 'gpuArray'), Ci{k} = gather(Ci{k}); end
                    if isa(Wc{k}, 'gpuArray'), Wc{k} = gather(Wc{k}); end
                end

            end

            FTile = multiBandBlending(Ci, Wc, opts.pyrLevels, useGPUBlend, opts.pyrSigma);

            % coverage: any place that had at least one contributor is "covered"
            WsumTile = single(anyValid);

            % Accumulate WsumTile
            for k = 1:numel(Wc), WsumTile = WsumTile + Wc{k}; end

        otherwise
            error('Unknown opts.blending.');
    end

    % At the END of the function, before return:
    if onGPU
        % Ensure outputs are on CPU
        if isa(FTile, 'gpuArray'), FTile = gather(FTile); end
        if isa(WsumTile, 'gpuArray'), WsumTile = gather(WsumTile); end

        % Clear intermediate GPU variables
        clear accumTile wsumTile bestW bestRGB Ci Wc
    end

end

% Per-image per-tile sampler (streaming) -----------------------------------
function [Svec, Mvec, Wangvec, Wfvec] = sampleOneTile( ...
        I, cam, DWt, ht, wt, onGPU, anglePow, srcWi, gaini)
    % SAMPLEONETILE Sample one image onto a panorama tile with weights and mask.
    %   [Svec, Mvec, Wangvec, Wfvec] = sampleOneTile(I, cam, DWt, ht, wt, onGPU, anglePow, srcWi, gaini)
    %   projects world directions DWt into image I using camera cam, then samples
    %   colors and weights. Returns flattened vectors for colors Svec, validity
    %   mask Mvec, angle-based weights Wangvec, and feather weights Wfvec.
    %
    % Inputs:
    %   I        - HxWx3 source image (uint8 or single)
    %   cam      - camera struct containing fields R and K
    %   DWt      - [T x 3] world direction vectors for tile pixels
    %   ht, wt   - tile height and width (scalars)
    %   onGPU    - logical flag: run on GPU
    %   anglePow - scalar angle power for view-angle weighting
    %   srcWi    - source weight map (HxW) for this image
    %   gaini    - 1x3 RGB multiplicative gain for this image
    %
    % Outputs:
    %   Svec    - [T x 3] sampled RGB colors (flattened)
    %   Mvec    - [T x 1] logical valid mask (finite samples & front-facing)
    %   Wangvec - [T x 1] angle-based (cosine) weights
    %   Wfvec   - [T x 1] feather weights sampled from srcWi

    arguments
        I (:, :, :) {mustBeNumeric}
        cam (1, 1) struct
        DWt (:, 3) {mustBeNumeric}
        ht (1, 1) {mustBeNumeric, mustBeFinite, mustBePositive}
        wt (1, 1) {mustBeNumeric, mustBeFinite, mustBePositive}
        onGPU (1, 1) logical
        anglePow (1, 1) {mustBeNumeric, mustBeFinite}
        srcWi (:, :) {mustBeNumeric}
        gaini (1, 3) {mustBeNumeric}
    end

    if ~isfield(cam, 'R') || ~isfield(cam, 'K')
        error('sampleOneTile:CamFields', 'cam must contain fields R and K.');
    end

    % Convert & gain
    if isa(I, 'uint8'), Ic = single(I) / 255; else, Ic = single(I); end
    Ic = bsxfun(@times, Ic, reshape(gaini, 1, 1, 3));
    if onGPU, Ic = gpuArray(Ic); end

    % Project WORLD dirs to this camera
    R = single(cam.R); K = single(cam.K);
    fx = K(1, 1); fy = K(2, 2); cx = K(1, 3); cy = K(2, 3);

    dirc = DWt * R.'; % [T x 3] in *camera* frame
    cxW = dirc(:, 1); cyW = dirc(:, 2); czW = dirc(:, 3);

    epsZ = single(1e-6);
    front = czW > epsZ;
    cz = max(czW, epsZ);

    u = fx * (cxW ./ cz) + cx;
    v = fy * (cyW ./ cz) + cy;

    % View-angle weight (cosine falloff)
    % For w2c R, camera +Z in WORLD coords is fw_world = R' * [0;0;1] = (R(3,:)).'
    % ---- in sampleOneTile() BEFORE computing Wangvec ----
    fw = R(3, :).'; % camera forward in WORLD coords
    Wangvec = max(0, DWt * fw) .^ single(anglePow); % [T x 1]
    Wangvec = Wangvec .* single(front); % zero out back-facing

    % Samples
    Svec = sampleBlock(Ic, u, v, ht, wt, onGPU); % [T x 3]
    Wf = sampleBlock(srcWi, u, v, ht, wt, onGPU); % [T x 1]
    Wfvec = Wf(:, 1); % feather only

    % Validity mask (independent of weights)
    Mvec = all(isfinite(Svec), 2) & Wangvec > 0; % discard back-facing

    % ---- ADD THIS BLOCK (exactly like the OOM path's behavior) ----
    bad = ~Mvec; % invalid or out-of-bounds

    if any(bad)
        Svec(bad, :) = 0; % kill NaNs in color
        Wfvec(bad) = 0; % kill NaNs in feather
        Wangvec(bad) = 0; % ensure zero weight everywhere bad
    end

end

function [xBoxes, yBoxes, centers] = allWarpedBoxes(images, cameras, mode, refIdx, opts, u0, v0, th0, h0, ph0)
    % ALLWARPEDBOXES Compute projected image boxes and centers on the panorama.
    %   [xBoxes, yBoxes, centers] = allWarpedBoxes(images, cameras, mode, refIdx, opts, ...)
    %   returns polygon coordinates and centers for each input image in panorama
    %   coordinates for annotation.
    %
    % Inputs:
    %   images  - cell array of source images
    %   cameras - struct array of camera params
    %   mode    - projection mode string
    %   refIdx  - reference camera index
    %   opts    - options struct
    %   u0,v0,th0,h0,ph0 - optional origin parameters depending on mode
    %
    % Outputs:
    %   xBoxes  - cell array of polygon X coordinates (per-image)
    %   yBoxes  - cell array of polygon Y coordinates (per-image)
    %   centers - Nx2 matrix of projected image centers

    arguments
        images cell
        cameras struct
        mode {mustBeTextScalar}
        refIdx (1, 1) {mustBeNumeric, mustBeFinite, mustBePositive}
        opts (1, 1) struct
        u0 {mustBeNumeric, mustBeScalarOrEmpty}
        v0 {mustBeNumeric, mustBeScalarOrEmpty}
        th0 {mustBeNumeric, mustBeScalarOrEmpty}
        h0 {mustBeNumeric, mustBeScalarOrEmpty}
        ph0 {mustBeNumeric, mustBeScalarOrEmpty}
    end

    N = numel(images);
    xBoxes = cell(N, 1); yBoxes = cell(N, 1); centers = zeros(N, 2);

    for i = 1:N
        [xPoly, yPoly, ctr] = warpedBBoxes(size(images{i}), cameras(i), mode, ...
            refIdx, cameras, opts, u0, v0, th0, h0, ph0, opts.fPan);
        xBoxes{i} = xPoly; yBoxes{i} = yPoly; centers(i, :) = ctr;
    end

end

function [xPoly, yPoly, centroid] = warpedBBoxes(imageSize, cam, mode, ...
        refIdx, cameras, opts, u0, v0, th0, h0, ph0, fPan)
    % WARPEDBBOXES Project the image boundary into panorama coordinates.
    %   [xPoly, yPoly, centroid] = warpedBBoxes(imageSize, cam, mode, refIdx, cameras, opts, ...)
    %   computes the closed image outline and the image center on the panorama surface.
    %
    % Inputs:
    %   imageSize - [H W C] size of the source image
    %   cam       - camera struct for this image
    %   mode      - projection mode string
    %   refIdx    - index of reference camera (for planar/stereographic)
    %   cameras   - struct array of all cameras
    %   opts      - options struct
    %   u0,v0,th0,h0,ph0 - optional origin parameters
    %   fPan      - panorama focal length (scalar)
    %
    % Outputs:
    %   xPoly    - 1xN vector of X outline coordinates (closed loop)
    %   yPoly    - 1xN vector of Y outline coordinates (closed loop)
    %   centroid - 1x2 projected image center [x y]

    arguments
        imageSize (:, :) {mustBeNumeric}
        cam (1, 1) struct
        mode {mustBeTextScalar}
        refIdx (1, 1) {mustBeNumeric, mustBeFinite, mustBePositive}
        cameras struct
        opts (1, 1) struct
        u0 {mustBeNumeric, mustBeScalarOrEmpty}
        v0 {mustBeNumeric, mustBeScalarOrEmpty}
        th0 {mustBeNumeric, mustBeScalarOrEmpty}
        h0 {mustBeNumeric, mustBeScalarOrEmpty}
        ph0 {mustBeNumeric, mustBeScalarOrEmpty}
        fPan (1, 1) {mustBeNumeric, mustBeFinite, mustBePositive}
    end

    Hc = imageSize(1); Wc = imageSize(2);

    % --- sample image BORDER instead of just 4 corners ---
    nEdge = max(256, ceil(max(imageSize(1:2)) / 4));

    epsPix = max(1, ceil(0.5 * max(Hc, Wc) / nEdge)); % scale w/ resolution (no magic 1)

    top_u = linspace(1 + epsPix, Wc - epsPix, nEdge);
    top_v = (1 + epsPix) * ones(1, nEdge);

    right_u = (Wc - epsPix) * ones(1, nEdge);
    right_v = linspace(1 + epsPix, Hc - epsPix, nEdge);

    bottom_u = linspace(Wc - epsPix, 1 + epsPix, nEdge);
    bottom_v = (Hc - epsPix) * ones(1, nEdge);

    left_u = (1 + epsPix) * ones(1, nEdge);
    left_v = linspace(Hc - epsPix, 1 + epsPix, nEdge);

    % Closed border (ends where it starts), then the image center as last point
    u = [top_u, right_u, bottom_u, left_u, (1 + Wc) / 2];
    v = [top_v, right_v, bottom_v, left_v, (1 + Hc) / 2];

    xy1 = [u; v; ones(1, numel(u))];

    rayC = cam.K \ xy1;
    rayW = cam.R' * rayC; % to world

    % Map world ray to panorama coords (u,v) or (theta,h) or (theta,phi)
    switch lower(mode)
        case 'planar'
            Rref = opts.Rref;
            rayR = Rref * rayW; zr = rayR(3, :);
            zr(zr <= 1e-6) = NaN; % behind the plane: not visible
            ur = rayR(1, :) ./ zr; vr = rayR(2, :) ./ zr; % plane coords
            x = (ur - u0) * fPan; y = (vr - v0) * fPan;

        case 'cylindrical'
            xw = rayW(1, :); yw = rayW(2, :); zw = rayW(3, :);
            theta = atan2(xw, zw); h = yw ./ hypot(xw, zw);
            x = (theta - th0) * fPan; y = (h - h0) * fPan;

        case 'spherical'
            xw = rayW(1, :); yw = rayW(2, :); zw = rayW(3, :);
            theta = atan2(xw, zw); phi = atan2(yw, hypot(xw, zw));
            x = (theta - th0) * fPan; y = (phi - ph0) * fPan;

        case 'equirectangular' % alias of 'spherical'
            xw = rayW(1, :); yw = rayW(2, :); zw = rayW(3, :);
            theta = atan2(xw, zw); phi = atan2(yw, hypot(xw, zw));
            x = (theta - th0) * fPan; y = (phi - ph0) * fPan;

        case 'stereographic'
            % Project to the reference camera frame first
            Rref = opts.Rref;
            rayR = Rref * rayW; % to ref camera frame
            % normalize direction
            nr = sqrt(sum(rayR .^ 2, 1));
            xr = rayR(1, :) ./ nr; yr = rayR(2, :) ./ nr; zr = rayR(3, :) ./ nr;

            % Stereographic forward map (plane tangent at +Z; project from -Z):
            % a = x / (1 + z),  b = y / (1 + z)
            denom = 1 + zr;
            % guard degenerate (z ~ -1)
            denom = max(denom, 1e-6);
            a = xr ./ denom;
            b = yr ./ denom;

            x = (a - u0) * fPan;
            y = (b - v0) * fPan;
        otherwise , error('mode');
    end

    % Canvas pixel 1 is at the origin (th0, u0, ...)
    x = x + 1; y = y + 1;

    xPoly = x(1:end - 1); yPoly = y(1:end - 1);
    centroid = [x(end), y(end)];
end

function srcW = warpWeights(images, N)
    % WARPWEIGHTS Build simple per-image feathering weights.
    %   srcW = warpWeights(images, N) returns a cell array of [h x w] single
    %   weight maps with a gentle center emphasis, one per input image.
    %
    % Inputs:
    %   images - cell array of source images
    %   N      - number of images
    %
    % Outputs:
    %   srcW   - cell array of [h x w] single weight maps

    arguments
        images cell
        N (1, 1) {mustBeNumeric, mustBeFinite, mustBePositive}
    end

    srcW = cell(N, 1);

    for i = 1:N
        [h, w, ~] = size(images{i});
        wx = ones(1, w, 'single');
        wx(1:ceil(w / 2)) = linspace(0, 1, ceil(w / 2));
        wx(floor(w / 2) + 1:w) = linspace(1, 0, w - floor(w / 2));
        wy = ones(h, 1, 'single');
        wy(1:ceil(h / 2)) = linspace(0, 1, ceil(h / 2));
        wy(floor(h / 2) + 1:h) = linspace(1, 0, h - floor(h / 2));
        srcW{i} = wy * wx; % [h x w], single
    end

end

function tf = canFit(bytesNeeded, onGPU)
    % CANFIT Quick check for available CPU/GPU memory.
    % tf = canFit(bytesNeeded, onGPU)
    % - bytesNeeded: required bytes.
    % - onGPU: true=GPU, false=CPU (default false).
    % Returns true if allocation is likely to fit (best-effort).
    %
    % Inputs:
    %   bytesNeeded - required number of bytes (scalar)
    %   onGPU       - logical flag; true to check GPU memory
    %
    % Outputs:
    %   tf - logical true if memory likely sufficient
    arguments
        bytesNeeded (1, 1) {mustBeNumeric, mustBeFinite, mustBeNonnegative}
        onGPU (1, 1) logical = false
    end

    if onGPU

        try
            g = gpuDevice;
            % leave a safety headroom (50%)
            tf = bytesNeeded < 0.5 * double(g.AvailableMemory);
        catch
            tf = false; % no GPU available / error
        end

    else
        % CPU side: use MaxPossibleArrayBytes as a proxy; keep a headroom
        try
            m = memory; % Windows/desktop MATLAB only
            tf = bytesNeeded < 0.5 * double(m.MaxPossibleArrayBytes);
        catch
            % Fallback if 'memory' unsupported (e.g., Linux w/o swap info):
            % be conservative (require < 2 GB).
            tf = bytesNeeded < 2e9;
        end

    end

end

function s = tern(cond, a, b)
    % TERN Ternary-like conditional selection.
    % s = tern(cond, a, b)
    %   Returns a, unchanged, when cond is true; otherwise returns b, unchanged.
    %
    % Notes:
    % - Selection is NOT element-wise. An array cond follows the rules of a
    %   MATLAB if statement: it is true only when it is nonempty and all of its
    %   elements are nonzero.
    % - Both a and b are evaluated by the caller before the selection is made.
    %
    % Examples:
    % - s = tern(true, 1, 2)              % returns 1
    % - s = tern([true false], 10, [1 2]) % returns [1 2] (not all true)
    %
    % Inputs:
    %   cond - logical or numeric condition, normally a scalar
    %   a    - value of any type, returned when cond is true
    %   b    - value of any type, returned when cond is false
    %
    % Outputs:
    %   s    - either a or b, with its type and size unchanged
    arguments
        cond {mustBeNumericOrLogical}
        a
        b
    end

    if cond
        s = a;
    else
        s = b;
    end

end

% ============================================================
function S = sampleBlock(Ic, u, v, H, W, onGPU)
    % SAMPLEBLOCK Vectorized bilinear sampling using interp2 with NaN extrapolation.
    %   S = sampleBlock(Ic, u, v, H, W, onGPU) samples the C-channel image Ic at
    %   query points (u,v) and returns S as a [numel(u) x C] array. Out-of-bounds yield NaN.
    %
    % Inputs:
    %   Ic    - HxWxC image (single or gpuArray)
    %   u,v   - column and row query coordinates (vectors of length T)
    %   H,W   - tile height and width (scalars; present to satisfy signature)
    %   onGPU - logical flag indicating whether sampling should use GPU arrays
    %
    % Outputs:
    %   S     - T x C sampled values; NaN indicates out-of-bounds

    arguments
        Ic (:, :, :) {mustBeNumeric}
        u (:, 1) {mustBeNumeric}
        v (:, 1) {mustBeNumeric}
        H (1, 1) {mustBeNumeric, mustBeFinite, mustBePositive}
        W (1, 1) {mustBeNumeric, mustBeFinite, mustBePositive}
        onGPU (1, 1) logical
    end

    % Touch H/W to avoid unused-arg warnings given signature constraints
    H = H; %#ok<NASGU>
    W = W; %#ok<NASGU>

    [h, w, C] = size(Ic); %#ok<ASGLU> % h,w unused except for grid creation

    % Build grids for interp2 (1..w columns, 1..h rows)
    X = single(1:w);
    Y = single(1:h);

    if onGPU
        % Ensure grids live on GPU when sampling on GPU
        X = gpuArray(X);
        Y = gpuArray(Y);
    end

    % Sanitize coords; any non-finite -> will yield NaN from interp2
    bad = ~isfinite(u) | ~isfinite(v);

    if any(bad, 'all')
        % No need to force -1; extrapval=NaN handles oob and bad points
        % but keep them finite to avoid interp2 errors
        u(bad) = 1; % arbitrary in-bounds
        v(bad) = 1;
    end

    % Allocate result like u (CPU or GPU), with C channels
    S = zeros(numel(u), C, 'like', u);

    % Interpolate each channel with NaN extrapolation
    if C == 1
        S(:, 1) = interp2(X, Y, Ic, u, v, 'linear', NaN);
    else

        for ch = 1:C
            S(:, ch) = interp2(X, Y, Ic(:, :, ch), u, v, 'linear', NaN);
        end

    end

end

% ============================================================
function [panoCropped, rect, didCrop] = cropNonzeroBbox(panorama, canvasColor)
    % CROPNONZEROBBOX Crop panorama to non-canvas content with small padding.
    %   [panoCropped, rect, didCrop] = cropNonzeroBbox(panorama, canvasColor)
    %   returns the cropped panorama, the crop rectangle [r1 r2 c1 c2], and a
    %   boolean didCrop.
    %
    % Inputs:
    %   panorama    - HxWx3 RGB image (uint8)
    %   canvasColor - text scalar 'white' or 'black' indicating background color
    %
    % Outputs:
    %   panoCropped - cropped H'xW'x3 panorama (or original if nothing to crop)
    %   rect        - [r1 r2 c1 c2] crop rectangle (1-based inclusive)
    %   didCrop     - logical true if cropping was performed

    arguments
        panorama (:, :, :) {mustBeNumeric}
        canvasColor {mustBeTextScalar}
    end

    % rect = [r1 r2 c1 c2] (1-based, inclusive), didCrop = true if cropped

    G = rgb2gray(panorama);

    if strcmpi(canvasColor, 'white')
        fg = (G < 255); % foreground is anything not pure white
    else
        fg = (G > 0); % foreground is anything not pure black
    end

    [r, c] = find(fg);

    if ~isempty(r)
        pad = 6; H = size(panorama, 1); W = size(panorama, 2);
        r1 = max(1, min(r) - pad); r2 = min(H, max(r) + pad);
        c1 = max(1, min(c) - pad); c2 = min(W, max(c) + pad);
        panoCropped = panorama(r1:r2, c1:c2, :);
        rect = [r1 r2 c1 c2];
        didCrop = true;
    else
        panoCropped = panorama;
        rect = [1 size(panorama, 1) 1 size(panorama, 2)];
        didCrop = false;
    end

end

% ============================================================
function cams = moveSeamToGap(cams, imgSize)
    % MOVESEAMTOGAP Rotate the world about +Y so the canvas cut lies in a gap.
    %   cams = moveSeamToGap(cams, imgSize) finds the widest range of azimuth
    %   that no image covers and turns all cameras about the vertical (Y) axis
    %   so that this range is centred on theta = +/-180 deg, where the
    %   cylindrical/spherical canvas is cut. Otherwise a panorama of slightly
    %   less than 360 deg is cut through an image and the empty range shows up
    %   as a black band inside the canvas.
    %
    %   Cameras are returned unchanged when there is no gap (closed 360 deg
    %   panorama) or when the cut already lies in an uncovered range.
    %
    % Inputs:
    %   cams    - struct array of camera parameters (K, R world-to-camera)
    %   imgSize - Nx3 array of per-image sizes
    %
    % Output:
    %   cams    - cameras with R replaced by R * Ry (relative poses unchanged)

    arguments
        cams struct
        imgSize (:, 3) {mustBeNumeric}
    end

    nBins = 3600; % 0.1 deg azimuth bins, bin 1 starts at -180 deg
    binW = 2 * pi / nBins;
    covered = false(1, nBins);

    for i = 1:numel(cams)
        H = imgSize(i, 1); W = imgSize(i, 2);
        [U, V] = meshgrid(linspace(1, W, 48), linspace(1, H, 32));
        rayW = cams(i).R' * (cams(i).K \ [U(:)'; V(:)'; ones(1, numel(U))]);
        theta = atan2(rayW(1, :), rayW(3, :));

        % Azimuth interval of this image, measured from its optical axis
        thetaC = atan2(cams(i).R(3, 1), cams(i).R(3, 3));
        rel = mod(theta - thetaC + pi, 2 * pi) - pi;
        b = floor((thetaC + min(rel) + pi) / binW):floor((thetaC + max(rel) + pi) / binW);
        covered(mod(b, nBins) + 1) = true;
    end

    if all(covered) || ~any(covered) || ~(covered(1) && covered(end))
        return
    end

    % Widest circular run of uncovered bins (bin 1 is covered: no wrap-around)
    d = diff([false, ~covered, false]);
    runStart = find(d == 1); runEnd = find(d == -1) - 1;
    [~, k] = max(runEnd - runStart);
    gapCentre = (runStart(k) + runEnd(k) - 1) / 2 * binW + binW / 2 - pi;

    % New azimuth = old azimuth + a, with gapCentre + a = pi
    a = pi - gapCentre;
    Ry = [cos(a), 0, sin(a); 0, 1, 0; -sin(a), 0, cos(a)];

    for i = 1:numel(cams)
        cams(i).R = cams(i).R * Ry';
    end

end

function [thetaMin, thetaMax] = padAzimuth(thetaMin, thetaMax, margin)
    % PADAZIMUTH Add a margin to the azimuth range, up to one full turn.
    %   [thetaMin, thetaMax] = padAzimuth(thetaMin, thetaMax, margin) widens the
    %   range by margin (a fraction of it) on both sides. A range over 360 deg
    %   would show the same scene, and its image boxes, at both canvas ends.
    %
    % Inputs:
    %   thetaMin, thetaMax - azimuth bounds (radians)
    %   margin             - margin as a fraction of the range
    %
    % Outputs:
    %   thetaMin, thetaMax - padded azimuth bounds (radians)

    arguments
        thetaMin (1, 1) {mustBeNumeric, mustBeFinite}
        thetaMax (1, 1) {mustBeNumeric, mustBeFinite}
        margin (1, 1) {mustBeNumeric, mustBeFinite}
    end

    mid = (thetaMin + thetaMax) / 2;
    span = min((thetaMax - thetaMin) * (1 + 2 * margin), 2 * pi);
    thetaMin = mid - span / 2; thetaMax = mid + span / 2;
end

function [thetaMin, thetaMax, heightMin, heightMax] = cylindricalBounds(cams, imgSize)
    % CYLINDRICALBOUNDS Compute cylindrical bounds (theta,h) over all cameras.
    %   [thetaMin, thetaMax, heightMin, heightMax] = cylindricalBounds(cams, imgSize)
    %   samples each camera frame and accumulates global min/max in cylindrical coords.
    %
    % Inputs:
    %   cams    - struct array of camera parameters (fields K,R,...)
    %   imgSize - Nx3 array of [H W C] per-image sizes
    %
    % Outputs:
    %   thetaMin, thetaMax - angular bounds (radians)
    %   heightMin, heightMax - height bounds (normalized plane units)

    arguments
        cams struct
        imgSize (:, 3) {mustBeNumeric}
    end

    thetaMin = inf; thetaMax = -inf; heightMin = inf; heightMax = -inf;
    nx = 48; ny = 32;

    parfor i = 1:numel(cams)
        H = imgSize(i, 1); W = imgSize(i, 2);
        xs = linspace(1, W, nx); ys = linspace(1, H, ny);
        [U, V] = meshgrid(xs, ys); u = U(:)'; v = V(:)';
        xy1 = [u; v; ones(1, numel(u), 'like', u)];
        rayC = cams(i).K \ xy1;
        rayW = cams(i).R' * rayC; % to world
        x = rayW(1, :); y = rayW(2, :); z = rayW(3, :);
        theta = atan2(x, z);
        h = y ./ hypot(x, z);
        thetaMin = min(thetaMin, min(theta)); thetaMax = max(thetaMax, max(theta));
        heightMin = min(heightMin, min(h)); heightMax = max(heightMax, max(h));
    end

end

function [thetaMin, thetaMax, phiMin, phiMax] = sphericalBounds(cams, imgSize)
    % SPHERICALBOUNDS Compute spherical bounds (theta,phi) over all cameras.
    %   [thetaMin, thetaMax, phiMin, phiMax] = sphericalBounds(cams, imgSize)
    %   samples each camera frame and accumulates global min/max in spherical coords.
    %
    % Inputs:
    %   cams    - struct array of camera parameters
    %   imgSize - Nx3 array of per-image sizes
    %
    % Outputs:
    %   thetaMin, thetaMax - azimuth angular bounds (radians)
    %   phiMin, phiMax     - elevation angular bounds (radians)

    arguments
        cams struct
        imgSize (:, 3) {mustBeNumeric}
    end

    thetaMin = inf; thetaMax = -inf; phiMin = inf; phiMax = -inf;
    nx = 48; ny = 32;

    parfor i = 1:numel(cams)
        H = imgSize(i, 1); W = imgSize(i, 2);
        xs = linspace(1, W, nx); ys = linspace(1, H, ny);
        [U, V] = meshgrid(xs, ys); u = U(:)'; v = V(:)';
        xy1 = [u; v; ones(1, numel(u), 'like', u)];
        rayC = cams(i).K \ xy1;
        rayW = cams(i).R' * rayC;
        x = rayW(1, :); y = rayW(2, :); z = rayW(3, :);
        theta = atan2(x, z);
        phi = atan2(y, hypot(x, z));
        thetaMin = min(thetaMin, min(theta)); thetaMax = max(thetaMax, max(theta));
        phiMin = min(phiMin, min(phi)); phiMax = max(phiMax, max(phi));
    end

end

function [isWide, spanDeg] = exceedsPlane(cams, imgSize)
    % EXCEEDSPLANE Check whether a panorama is too wide for a planar projection.
    %   [isWide, spanDeg] = exceedsPlane(cams, imgSize) is true when the images
    %   cover 180 deg or more of azimuth and also do not fit in front of the
    %   mean viewing direction. The second test keeps narrow panoramas that
    %   look steeply up or down, whose azimuth range is large near the pole.
    %
    % Inputs:
    %   cams    - struct array of camera parameters (K, R world-to-camera)
    %   imgSize - Nx3 array of per-image sizes
    %
    % Outputs:
    %   isWide  - true when no planar view can show the whole panorama
    %   spanDeg - horizontal span (degrees)

    arguments
        cams struct
        imgSize (:, 3) {mustBeNumeric}
    end

    % Bounds must not wrap at +/-180 deg
    [thetaMin, thetaMax] = sphericalBounds(moveSeamToGap(cams, imgSize), imgSize);
    spanDeg = rad2deg(thetaMax - thetaMin);
    isWide = false;
    if spanDeg < 180, return, end

    meanAxis = zeros(3, 1);

    for i = 1:numel(cams)
        meanAxis = meanAxis + cams(i).R(3, :)';
    end

    % An image is in front of the plane when all four corners are
    for i = 1:numel(cams)
        H = imgSize(i, 1); W = imgSize(i, 2);
        rayW = cams(i).R' * (cams(i).K \ [1 W W 1; 1 1 H H; 1 1 1 1]);
        isWide = isWide || any(meanAxis' * rayW <= 0);
    end

end

function Rview = centeredView(cams, imgSize, Rfallback)
    % CENTEREDVIEW Level view rotation towards the middle of the panorama.
    %   Rview = centeredView(cams, imgSize, Rfallback) returns the world->view
    %   rotation whose optical axis bisects the azimuth and elevation ranges
    %   covered by the images. The rectilinear stretch grows as 1/cos(angle)^2
    %   away from the axis, so equal angles on both sides give the smallest
    %   worst-case stretch. The view has no roll (world Y stays vertical).
    %
    %   A panorama of 180 deg or more does not fit on a plane from any
    %   direction; Rfallback is returned in that case.
    %
    % Inputs:
    %   cams      - struct array of camera parameters (K, R world-to-camera)
    %   imgSize   - Nx3 array of per-image sizes
    %   Rfallback - 3x3 rotation used for panoramas of 180 deg or more
    %
    % Output:
    %   Rview     - 3x3 world->view rotation

    arguments
        cams struct
        imgSize (:, 3) {mustBeNumeric}
        Rfallback (3, 3) {mustBeNumeric, mustBeFinite}
    end

    % Bounds must not wrap at +/-180 deg. The returned view is expressed in the
    % original world frame: undo the azimuth shift through the first camera.
    shifted = moveSeamToGap(cams, imgSize);
    [thetaMin, thetaMax, phiMin, phiMax] = sphericalBounds(shifted, imgSize);

    if thetaMax - thetaMin >= pi
        Rview = Rfallback;
        return
    end

    t = (thetaMin + thetaMax) / 2; p = (phiMin + phiMax) / 2;
    Rview = [cos(t), 0, -sin(t); ...
                 -sin(p) * sin(t), cos(p), -sin(p) * cos(t); ...
                 cos(p) * sin(t), sin(p), cos(p) * cos(t)];
    Rview = Rview * shifted(1).R' * cams(1).R;
end

function [hMin, hMax] = viewHeight(cams, imgSize, Rview)
    % VIEWHEIGHT Scene height range around a view, without planar stretch.
    %   [hMin, hMax] = viewHeight(cams, imgSize, Rview) returns the cylindrical
    %   height range (tangent of the elevation) in the frame of the view. On
    %   the optical axis it equals the planar coordinate v.
    %
    % Inputs:
    %   cams    - struct array of camera parameters (K, R world-to-camera)
    %   imgSize - Nx3 array of per-image sizes
    %   Rview   - 3x3 world->view rotation
    %
    % Outputs:
    %   hMin, hMax - height bounds (normalized plane units)

    arguments
        cams struct
        imgSize (:, 3) {mustBeNumeric}
        Rview (3, 3) {mustBeNumeric, mustBeFinite}
    end

    for i = 1:numel(cams)
        cams(i).R = cams(i).R * Rview';
    end

    [~, ~, hMin, hMax] = cylindricalBounds(cams, imgSize);
end

function [uMin, uMax, vMin, vMax] = planarBounds( ...
        cams, imgSize, Rref, robustPct, uvAbsCap)
    % PLANARBOUNDS Robust bounds on the reference image plane z_ref = +1.
    %   [uMin, uMax, vMin, vMax] = planarBounds(cams, imgSize, Rref, robustPct, uvAbsCap)
    %   computes planar coordinate bounds with percentile clipping and hard caps.
    %
    % Inputs:
    %   cams      - struct array of cameras
    %   imgSize   - Nx3 array of per-image sizes
    %   Rref      - 3x3 reference rotation (world->ref)
    %   robustPct - [low high] percentiles for clipping
    %   uvAbsCap  - hard cap for u/v values (scalar)
    %
    % Outputs:
    %   uMin,uMax - planar u bounds
    %   vMin,vMax - planar v bounds

    arguments
        cams struct
        imgSize (:, 3) {mustBeNumeric}
        Rref (3, 3) {mustBeNumeric, mustBeFinite}
        robustPct (1, 2) {mustBeNumeric}
        uvAbsCap (1, 1) {mustBeNumeric}
    end

    uMin = inf; uMax = -inf;
    vMin = inf; vMax = -inf;

    nx = 48; ny = 32; % coarse interior
    ne = 512; % dense borders
    zEps = 1e-4; % slightly bigger than before for stability

    parfor i = 1:numel(cams)
        H = imgSize(i, 1); W = imgSize(i, 2);

        % interior samples
        xs = linspace(1, W, nx); ys = linspace(1, H, ny);
        [U, V] = meshgrid(xs, ys); u = U(:)'; v = V(:)';

        % border samples
        xb = linspace(1, W, ne); yb = linspace(1, H, ne);
        ub = [xb, xb, ones(1, ne), W * ones(1, ne)];
        vb = [ones(1, ne), H * ones(1, ne), yb, yb];

        u = [u, ub]; v = [v, vb];

        xy1 = [u; v; ones(1, numel(u), 'like', u)];
        rayC = cams(i).K \ xy1;
        rayW = cams(i).R' * rayC; % to world
        rayR = Rref * rayW; % to ref camera frame

        zr = rayR(3, :);
        m = zr > zEps; % strictly front-facing and away from grazing

        if ~any(m), continue; end

        ur = rayR(1, m) ./ zr(m);
        vr = rayR(2, m) ./ zr(m);

        % Hard cap to avoid extreme blow-ups
        if isfinite(uvAbsCap) && uvAbsCap > 0
            ur = max(-uvAbsCap, min(uvAbsCap, ur));
            vr = max(-uvAbsCap, min(uvAbsCap, vr));
        end

        % Per-camera percentile clip (robust bounds)
        lowPct = robustPct(1); hiPct = robustPct(2);
        uLow = prctile(ur, lowPct); uHi = prctile(ur, hiPct);
        vLow = prctile(vr, lowPct); vHi = prctile(vr, hiPct);

        % Update global bounds
        uMin = min(uMin, uLow); uMax = max(uMax, uHi);
        vMin = min(vMin, vLow); vMax = max(vMax, vHi);
    end

    % Safety: if something went wrong, fall back to a sane box
    if ~isfinite(uMin) || ~isfinite(uMax) || uMin >= uMax
        uMin = -1; uMax = 1;
    end

    if ~isfinite(vMin) || ~isfinite(vMax) || vMin >= vMax
        vMin = -1; vMax = 1;
    end

end

function [aMin, aMax, bMin, bMax] = stereographicBounds( ...
        cams, imgSize, Rref, robustPct, absCap)
    % STEREOGRAPHICBOUNDS Robust bounds on the stereographic plane.
    %   [aMin, aMax, bMin, bMax] = stereographicBounds(cams, imgSize, Rref, robustPct, absCap)
    %   computes bounds after stereographic mapping with percentile clipping and caps.
    %
    % Inputs:
    %   cams      - struct array of cameras
    %   imgSize   - Nx3 array of per-image sizes
    %   Rref      - 3x3 reference rotation (world->ref)
    %   robustPct - percentile clip bounds [low high]
    %   absCap    - absolute cap for stereographic coords
    %
    % Outputs:
    %   aMin,aMax - stereographic a bounds
    %   bMin,bMax - stereographic b bounds

    arguments
        cams struct
        imgSize (:, 3) {mustBeNumeric}
        Rref (3, 3) {mustBeNumeric, mustBeFinite}
        robustPct (1, 2) {mustBeNumeric}
        absCap (1, 1) {mustBeNumeric}
    end

    aMin = inf; aMax = -inf;
    bMin = inf; bMax = -inf;

    nx = 48; ny = 32; % interior grid
    ne = 512; % dense borders

    parfor i = 1:numel(cams)
        H = imgSize(i, 1); W = imgSize(i, 2);

        % interior samples
        xs = linspace(1, W, nx); ys = linspace(1, H, ny);
        [U, V] = meshgrid(xs, ys); u = U(:)'; v = V(:)';

        % border samples
        xb = linspace(1, W, ne); yb = linspace(1, H, ne);
        ub = [xb, xb, ones(1, ne), W * ones(1, ne)];
        vb = [ones(1, ne), H * ones(1, ne), yb, yb];

        u = [u, ub]; v = [v, vb];

        xy1 = [u; v; ones(1, numel(u), 'like', u)];
        rayC = cams(i).K \ xy1; % camera frame (not unit)
        rayW = cams(i).R' * rayC; % to world
        rayR = Rref * rayW; % to ref frame

        % normalize to unit directions
        nr = sqrt(sum(rayR .^ 2, 1));
        xr = rayR(1, :) ./ nr; yr = rayR(2, :) ./ nr; zr = rayR(3, :) ./ nr;

        % stereographic forward map (plane tangent at +Z; project from -Z)
        denom = 1 + zr;
        % avoid explosion near zr ~ -1 (those go to infinity anyway)
        valid = denom > 1e-6;
        if ~any(valid), continue; end

        a = xr(valid) ./ denom(valid);
        b = yr(valid) ./ denom(valid);

        % optional hard cap (like planar uvAbsCap)
        if isfinite(absCap) && absCap > 0
            a = max(-absCap, min(absCap, a));
            b = max(-absCap, min(absCap, b));
        end

        % per-camera percentile clip then update global
        lowPct = robustPct(1); hiPct = robustPct(2);
        aLow = prctile(a, lowPct); aHi = prctile(a, hiPct);
        bLow = prctile(b, lowPct); bHi = prctile(b, hiPct);

        aMin = min(aMin, aLow); aMax = max(aMax, aHi);
        bMin = min(bMin, bLow); bMax = max(bMax, bHi);
    end

    % safety fallback
    if ~isfinite(aMin) || ~isfinite(aMax) || aMin >= aMax
        aMin = -1; aMax = 1;
    end

    if ~isfinite(bMin) || ~isfinite(bMax) || bMin >= bMax
        bMin = -1; bMax = 1;
    end

end
