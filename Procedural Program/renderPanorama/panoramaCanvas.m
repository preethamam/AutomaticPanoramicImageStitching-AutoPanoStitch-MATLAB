function [canvas, mode] = panoramaCanvas(cameras, imgSize, mode, refIdx, opts)
    %PANORAMACANVAS Choose the view and the canvas size of a panorama.
    %
    % Syntax
    %   [canvas, mode] = panoramaCanvas(cameras, imgSize, mode, refIdx, opts)
    %
    % Description
    %   Finds the part of the projection surface that the images cover. The result
    %   describes every projection, and flat scans, in the same way: the ray of a
    %   canvas pixel depends on the surface only, and one 3-by-3 matrix per image
    %   maps the ray to image pixels.
    %
    % Inputs
    %   cameras - 1-by-N struct array with the fields R (world to camera), K and
    %             isPlanar, and H2refined (image to canvas) for flat scans.
    %   imgSize - N-by-3 image sizes.
    %   mode    - Result of baseProjection, 'perspective' (same as 'planar') or
    %             'auto' (see chooseProjection). Ignored for flat scans.
    %   refIdx  - Reference camera.
    %   opts    - Struct with the fields fPan, anglePower, margin, pixelPad,
    %             robustPct, uvAbsCap, autoRef, planarView, planarVertStretch and
    %             planarWideAction (see renderPanorama).
    %
    % Outputs
    %   canvas - Struct with the fields
    %              surface    - 'sphere' | 'cylinder' | 'mercator' | 'vedutismo' |
    %                           'fisheye' | 'orthographic' | 'plane' |
    %                           'stereographic' | 'flat'; formulas in raysToSurface
    %              size       - [height width] in pixels
    %              origin     - surface coordinates of pixel (1,1), [horizontal vertical]
    %              scale      - pixels per surface unit, [horizontal vertical]
    %              toImage    - 3-by-3-by-N, canvas ray to homogeneous image pixel
    %              imageSizes - N-by-3 image sizes
    %              anglePower - exponent of the view-angle weight, 0 for flat scans
    %              period     - pixels per full turn, Inf if the canvas does not wrap
    %              edgePad    - fixed border in pixels on each side
    %              transposed - true: the azimuth of the surface runs down the
    %                           canvas (transverse projections); period is vertical
    %              limit      - radius of the visible circle ('fisheye'), Inf: none
    %              stretched  - true: grows far beyond the image size, so the
    %                           megapixel limit applies
    %   mode   - Projection used. A planar panorama of 180 deg or more becomes
    %            'cylindrical' (opts.planarWideAction). 'auto' becomes the
    %            chosen projection, 'planar' for flat scans.
    %
    % See also: projectionNames, raysToSurface, renderPanorama, warpToCanvas

    arguments
        cameras struct
        imgSize (:, 3) {mustBeNumeric, mustBePositive}
        mode {mustBeTextScalar}
        refIdx (1, 1) double {mustBeInteger, mustBePositive}
        opts (1, 1) struct
    end

    N = numel(cameras);
    canvas = struct('surface', '', 'size', [1 1], 'origin', [0 0], 'scale', opts.fPan * [1 1], ...
        'toImage', zeros(3, 3, N), 'imageSizes', imgSize, 'anglePower', opts.anglePower, ...
        'period', Inf, 'edgePad', 0, 'transposed', false, 'limit', Inf, ...
        'stretched', false);

    % ---- Flat scans: homographies to a common plane ----
    if cameras(1).isPlanar
        canvas = flatCanvas(canvas, cameras, imgSize);
        if strcmpi(mode, 'auto'), mode = 'planar'; end
        return
    end

    if strcmpi(mode, 'auto'), mode = chooseProjection(cameras, imgSize); end

    % ---- Projections with their own view direction ----
    if ismember(lower(mode), {'fisheye', 'orthographic', 'vedutismo', ...
            'transversevedutismo', 'stereographicdown'})
        canvas = viewCanvas(canvas, cameras, imgSize, mode, opts);
        return
    end

    % ---- A plane cannot show a panorama of 180 deg or more ----
    planarView = lower(validatestring(opts.planarView, {'center', 'minCanvas', 'reference'}, ...
        'renderPanorama', 'opts.planarView'));
    isPlane = ismember(lower(mode), {'planar', 'perspective'});
    spanDeg = 0;

    if isPlane
        [isWide, spanDeg] = exceedsPlane(cameras, imgSize);

        if isWide && strcmpi(opts.planarWideAction, 'cylindrical')
            warning('renderPanorama:PlanarTooWide', ...
                ['Panorama spans %.0f deg horizontally; a planar projection must stay below 180 deg. ', ...
                 'Rendering cylindrical instead.'], spanDeg);
            mode = 'cylindrical'; isPlane = false;
        elseif isWide
            warning('renderPanorama:PlanarTooWide', ...
                ['Panorama spans %.0f deg horizontally; a planar projection must stay below 180 deg. ', ...
                 'Parts of the scene will be missing.'], spanDeg);
        end

    end

    isStereographic = strcmpi(mode, 'stereographic');
    Rview = eye(3); % world to view; only the flat projections need a view direction

    if isPlane || isStereographic
        surface = 'plane';
        if isStereographic, surface = 'stereographic'; end
        rays = imageRays(cameras, imgSize, 512);
        Rview = cameras(refIdx).R;

        % Input image that gives the smallest canvas. 'center' needs it only as
        % fallback: 180 deg or more has no centered view
        if (isStereographic && opts.autoRef) || (isPlane && (strcmp(planarView, 'mincanvas') || ...
                (strcmp(planarView, 'center') && spanDeg >= 180)))
            bestArea = Inf;

            for i = 1:N
                limits = padLimits(viewLimits(rays, cameras(i).R, surface, opts), opts);
                area = prod(limits(2, :) - limits(1, :));
                if area < bestArea, bestArea = area; Rview = cameras(i).R; end
            end

        end

        if isPlane && strcmp(planarView, 'center')
            % Look at the middle of the panorama, not along an existing camera
            Rview = centeredView(cameras, imgSize, Rview);
        end

        limits = viewLimits(rays, Rview, surface, opts);

        if isPlane && isfinite(opts.planarVertStretch)
            % v = h / cos(theta): the corners of a wide panorama flare out far
            % beyond the scene height h, so limit v to a multiple of h
            [hMin, hMax] = viewHeight(cameras, imgSize, Rview);
            hHalf = opts.planarVertStretch * (hMax - hMin) / 2;
            limits(1, 2) = max(limits(1, 2), (hMin + hMax) / 2 - hHalf);
            limits(2, 2) = min(limits(2, 2), (hMin + hMax) / 2 + hHalf);
        end

        limits = padLimits(limits, opts);
        canvas.surface = surface;
        canvas.edgePad = opts.pixelPad;
        canvas.stretched = true;
    else
        canvas.transposed = startsWith(mode, 'transverse', 'IgnoreCase', true);

        if canvas.transposed
            % The axis of the surface is horizontal: swap right and down
            Rside = [0 1 0; 1 0 0; 0 0 1] * viewToward(cameras, imgSize, 0);
            for i = 1:N, cameras(i).R = cameras(i).R * Rside'; end
        end

        % Cut wrap-around canvases inside an empty azimuth gap, not through an image
        cameras = moveSeamToGap(cameras, imgSize);

        switch lower(mode)
            case {'cylindrical', 'transversecylindrical'}
                canvas.surface = 'cylinder';
                [thetaMin, thetaMax, low, high] = cylindricalBounds(cameras, imgSize);

                if canvas.transposed
                    [low, high] = limitRange(low, high, tand(80), mode, 'more than 80 deg left or right');
                end

            case {'spherical', 'transversespherical'}
                canvas.surface = 'sphere';
                [thetaMin, thetaMax, low, high] = sphericalBounds(cameras, imgSize);
            case {'mercator', 'transversemercator'}
                canvas.surface = 'mercator';
                [thetaMin, thetaMax, low, high] = sphericalBounds(cameras, imgSize);
                side = 'above or below the horizon';
                if canvas.transposed, side = 'left or right'; end
                [low, high] = limitRange(asinh(tan(low)), asinh(tan(high)), asinh(tand(85)), ...
                    mode, ['more than 85 deg ', side]);
            otherwise
                error('renderPanorama:Mode', 'Unknown projection: %s', mode);
        end

        [thetaMin, thetaMax] = padAzimuth(thetaMin, thetaMax, opts.margin);
        pad = opts.margin * (high - low);
        limits = [thetaMin, low - pad; thetaMax, high + pad];
        canvas.period = 2 * pi * opts.fPan;
    end

    if canvas.transposed, limits = fliplr(limits); end
    canvas.origin = limits(1, :);
    canvas.size = max(1, ceil(opts.fPan * fliplr(limits(2, :) - limits(1, :))));

    for i = 1:N
        canvas.toImage(:, :, i) = cameras(i).K * cameras(i).R * Rview';
    end

end

function canvas = viewCanvas(canvas, cameras, imgSize, mode, opts)
    % VIEWCANVAS Canvas of a projection that looks in a direction of its own.
    %   canvas = viewCanvas(canvas, cameras, imgSize, mode, opts)
    %
    % Inputs:
    %   canvas  - canvas struct to fill in (see panoramaCanvas)
    %   cameras - struct array of camera parameters (K, R world-to-camera)
    %   imgSize - N-by-3 image sizes
    %   mode    - name of the projection
    %   opts    - options struct (see panoramaCanvas)
    %
    % Outputs:
    %   canvas - completed canvas struct

    arguments
        canvas (1, 1) struct
        cameras struct
        imgSize (:, 3) {mustBeNumeric}
        mode (1, :) char
        opts (1, 1) struct
    end

    rays = imageRays(cameras, imgSize, 512);

    switch lower(mode)
        case 'stereographicdown' % straight down
            canvas.surface = 'stereographic';
            canvas.stretched = true;
            canvas.edgePad = opts.pixelPad;
            Rview = viewToward(cameras, imgSize, pi / 2);
            limits = padLimits(viewLimits(rays, Rview, canvas.surface, opts), opts);

        case {'fisheye', 'orthographic'}
            canvas.surface = lower(mode);
            Rview = viewToward(cameras, imgSize);
            full = 1; % radius that shows everything the projection can show
            if strcmp(canvas.surface, 'fisheye'), full = pi - 1e-3; canvas.limit = full; end
            limits = surfaceLimits(rays, Rview, canvas, full * [1 1], mode, 'more than 90 deg from the center');

            pad = opts.margin * (limits(2, :) - limits(1, :));
            limits = max(min(limits + [-pad; pad], full), -full);

        case {'vedutismo', 'transversevedutismo'}
            canvas.surface = 'vedutismo';
            canvas.stretched = true;
            canvas.transposed = startsWith(mode, 'transverse', 'IgnoreCase', true);

            if canvas.transposed
                % The axis of the cylinder is horizontal: swap right and down
                Rview = [0 1 0; 1 0 0; 0 0 1] * viewToward(cameras, imgSize);
            else
                Rview = viewToward(cameras, imgSize, 0); % level: vertical lines stay vertical
            end

            limits = surfaceLimits(rays, Rview, canvas, [2 * tand(120 / 2), 4], mode, ...
                'more than 120 deg from the center, or too close to the axis');
            pad = opts.margin * (limits(2, :) - limits(1, :));
            limits = limits + [-pad; pad];
    end

    if canvas.transposed, limits = fliplr(limits); end
    canvas.origin = limits(1, :);
    canvas.size = max(1, ceil(opts.fPan * fliplr(limits(2, :) - limits(1, :))));

    for i = 1:numel(cameras)
        canvas.toImage(:, :, i) = cameras(i).K * cameras(i).R * Rview';
    end

end

function limits = surfaceLimits(rays, Rview, canvas, largest, mode, hiddenPart)
    % SURFACELIMITS Bounds of the images on the surface, within a largest size.
    %   limits = surfaceLimits(rays, Rview, canvas, largest, mode, hiddenPart)
    %   warns when more than 1% of the sample points are not shown.
    %
    % Inputs:
    %   rays       - 3-by-P-by-N world directions from imageRays
    %   Rview      - 3x3 world->surface rotation
    %   canvas     - canvas struct; uses surface and limit
    %   largest    - largest [|a| |b|]
    %   mode       - name of the projection, for the warning
    %   hiddenPart - description of the part that is not shown, for the warning
    %
    % Outputs:
    %   limits - [aMin bMin; aMax bMax]

    arguments
        rays (3, :, :) double
        Rview (3, 3) double
        canvas (1, 1) struct
        largest (1, 2) double {mustBePositive}
        mode (1, :) char
        hiddenPart (1, :) char
    end

    [a, b] = raysToSurface(Rview * reshape(rays, 3, []), canvas.surface, canvas.limit);
    shown = abs(a) <= largest(1) & abs(b) <= largest(2);

    if mean(shown) < 0.99
        warning('renderPanorama:PartsHidden', ...
            'The %s projection does not show parts of the images (%s).', mode, hiddenPart);
    end

    % An image that crosses a limit reaches the edge of the canvas
    a = max(min(a, largest(1)), -largest(1)); b = max(min(b, largest(2)), -largest(2));
    limits = [min(a), min(b); max(a), max(b)];

    if ~all(limits(1, :) < limits(2, :)) % nothing visible
        limits = [-largest; largest];
    end

end

function [low, high] = limitRange(low, high, largest, mode, hiddenPart)
    % LIMITRANGE Keep bounds away from the poles, where the surface is infinite.
    %   [low, high] = limitRange(low, high, largest, mode, hiddenPart) warns when
    %   the bounds are cut.
    %
    % Inputs:
    %   low, high  - bounds in surface units
    %   largest    - largest absolute value
    %   mode       - name of the projection, for the warning
    %   hiddenPart - description of the part that is not shown, for the warning
    %
    % Outputs:
    %   low, high - bounds within [-largest, largest]

    arguments
        low (1, 1) double
        high (1, 1) double
        largest (1, 1) double {mustBePositive}
        mode {mustBeTextScalar}
        hiddenPart (1, :) char
    end

    if max(abs([low, high])) > largest
        warning('renderPanorama:PartsHidden', ...
            'The %s projection does not show parts of the images (%s).', mode, hiddenPart);
        low = max(min(low, largest), -largest); high = max(min(high, largest), -largest);
        if low >= high, low = -largest; high = largest; end % nothing visible
    end

end

function mode = chooseProjection(cameras, imgSize)
    % CHOOSEPROJECTION Projection that suits the angles a panorama covers.
    %   mode = chooseProjection(cameras, imgSize)
    %   A plane stretches the scene by 1/cos(angle)^2 away from the view
    %   direction, and a cylinder does so away from the horizon. Both reach a
    %   factor of 2 at 45 deg, which is the limit for each:
    %     'planar'      - everything within 45 deg of the center, left, right,
    %                     up and down
    %     'cylindrical' - wider, but within 45 deg of the horizon
    %     'spherical'   - everything else
    %
    % Inputs:
    %   cameras - struct array of camera parameters (K, R world-to-camera)
    %   imgSize - N-by-3 image sizes
    %
    % Outputs:
    %   mode - 'planar' | 'cylindrical' | 'spherical'

    arguments
        cameras struct
        imgSize (:, 3) {mustBeNumeric}
    end

    % Bounds must not wrap at +/-180 deg
    [thetaMin, thetaMax, phiMin, phiMax] = sphericalBounds(moveSeamToGap(cameras, imgSize), imgSize);
    mode = 'spherical';

    if max(abs([phiMin, phiMax])) <= pi / 4
        mode = 'cylindrical';
    end

    if thetaMax - thetaMin < pi
        q = centeredView(cameras, imgSize, eye(3)) * reshape(imageRays(cameras, imgSize), 3, []);

        % Within 45 deg of the view direction: |x| <= z and |y| <= z
        if all(max(abs(q(1:2, :)), [], 1) <= q(3, :))
            mode = 'planar';
        end

    end

    fprintf('Automatic projection: %s (the images cover %.0f x %.0f deg)\n', mode, ...
        rad2deg(thetaMax - thetaMin), rad2deg(phiMax - phiMin));
end

function canvas = flatCanvas(canvas, cameras, imgSize)
    % FLATCANVAS Canvas of a flat scene.
    %   canvas = flatCanvas(canvas, cameras, imgSize)
    %
    % Inputs:
    %   canvas  - canvas struct to fill in (see panoramaCanvas)
    %   cameras - struct array with the field H2refined (image to canvas plane)
    %   imgSize - N-by-3 image sizes
    %
    % Outputs:
    %   canvas - completed canvas struct

    arguments
        canvas (1, 1) struct
        cameras struct
        imgSize (:, 3) {mustBeNumeric}
    end

    N = numel(cameras);
    xLimits = zeros(N, 2); yLimits = zeros(N, 2);

    for i = 1:N
        H = cameras(i).H2refined;
        [xLimits(i, :), yLimits(i, :)] = outputLimitsScratch(H, [1, imgSize(i, 2)], [1, imgSize(i, 1)]);
        side = sign(H(3, :) * [imgSize(i, 2) / 2; imgSize(i, 1) / 2; 1]); % side of the image center
        canvas.toImage(:, :, i) = side * (H \ eye(3));
    end

    low = [min(xLimits(:, 1)), min(yLimits(:, 1))];
    extent = [max(xLimits(:, 2)), max(yLimits(:, 2))] - low;
    canvas.surface = 'flat';
    canvas.size = max(1, round(fliplr(extent)));
    canvas.origin = low;
    canvas.scale = fliplr(canvas.size) ./ extent;
    canvas.anglePower = 0;
end

function rays = imageRays(cams, imgSize, edgePoints)
    % IMAGERAYS World directions of sample points in every image.
    %   rays = imageRays(cams, imgSize, edgePoints)
    %
    % Inputs:
    %   cams       - struct array of camera parameters (K, R world-to-camera)
    %   imgSize    - Nx3 array of per-image sizes
    %   edgePoints - number of extra points on each image edge
    %
    % Outputs:
    %   rays - 3-by-P-by-N directions (not normalized): a 48-by-32 grid and the
    %          edge points of each image

    arguments
        cams struct
        imgSize (:, 3) {mustBeNumeric}
        edgePoints (1, 1) double {mustBeInteger, mustBeNonnegative} = 0
    end

    rays = zeros(3, 48 * 32 + 4 * edgePoints, numel(cams));

    for i = 1:numel(cams)
        H = imgSize(i, 1); W = imgSize(i, 2);
        [u, v] = meshgrid(linspace(1, W, 48), linspace(1, H, 32));
        xe = linspace(1, W, edgePoints); ye = linspace(1, H, edgePoints);
        low = ones(1, edgePoints);
        u = [u(:)', xe, xe, low, W * low]; v = [v(:)', low, H * low, ye, ye];
        rays(:, :, i) = cams(i).R' * (cams(i).K \ [u; v; ones(1, numel(u))]);
    end

end

function limits = viewLimits(rays, Rview, surface, opts)
    % VIEWLIMITS Robust bounds on the planar or stereographic surface.
    %   limits = viewLimits(rays, Rview, surface, opts) ignores a few percent of
    %   the points of each image, which removes extreme stretch.
    %
    % Inputs:
    %   rays    - 3-by-P-by-N world directions from imageRays
    %   Rview   - 3x3 world->view rotation
    %   surface - 'plane' | 'stereographic'
    %   opts    - options struct; uses robustPct ([low high] percentiles) and
    %             uvAbsCap (largest absolute coordinate)
    %
    % Outputs:
    %   limits - [xMin yMin; xMax yMax]; symmetric for 'stereographic'

    arguments
        rays (3, :, :) double
        Rview (3, 3) double
        surface (1, :) char
        opts (1, 1) struct
    end

    P = size(rays, 2); N = size(rays, 3);
    q = Rview * reshape(rays, 3, []);

    if strcmp(surface, 'plane')
        z = q(3, :);
        z(z <= 1e-4) = NaN; % behind the plane or grazing it
    else
        z = q(3, :) + sqrt(sum(q .^ 2, 1)); % seen from the opposite pole
        z(z <= 1e-6 * (z - q(3, :))) = NaN;
    end

    limits = zeros(2);

    for k = 1:2
        s = q(k, :) ./ z;
        if isfinite(opts.uvAbsCap), s = min(max(s, -opts.uvAbsCap), opts.uvAbsCap); end
        s = sort(reshape(s, P, N), 1); % NaN last
        n = sum(~isnan(s), 1);
        s = s(:, n > 0); n = n(n > 0);
        ends = [Inf, -Inf];

        for e = 1:2
            if isempty(n), break; end
            % Percentile of each image, interpolated like prctile
            pos = min(max(opts.robustPct(e) / 100 * n + 0.5, 1), n);
            k0 = floor(pos); f = pos - k0; offset = (0:numel(n) - 1) * P;
            values = s(k0 + offset) .* (1 - f) + s(min(k0 + 1, n) + offset) .* f;
            if e == 1, ends(1) = min(values); else, ends(2) = max(values); end
        end

        if ~(ends(1) < ends(2)), ends = [-1, 1]; end % nothing usable
        limits(:, k) = ends;
    end

    if strcmp(surface, 'stereographic')
        % Centered, square canvas (like PTGui)
        limits = max(abs(limits(:))) * [-1, -1; 1, 1];
    end

end

function limits = padLimits(limits, opts)
    % PADLIMITS Add the relative and the fixed margin to the bounds.
    %   limits = padLimits(limits, opts)
    %
    % Inputs:
    %   limits - [xMin yMin; xMax yMax] in surface units
    %   opts   - options struct; uses margin (fraction), pixelPad and fPan
    %
    % Outputs:
    %   limits - wider bounds

    arguments
        limits (2, 2) double
        opts (1, 1) struct
    end

    pad = opts.margin * (limits(2, :) - limits(1, :)) + opts.pixelPad / opts.fPan;
    limits = limits + [-pad; pad];
end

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
    % CYLINDRICALBOUNDS Cylindrical bounds over all cameras.
    %   [thetaMin, thetaMax, heightMin, heightMax] = cylindricalBounds(cams, imgSize)
    %
    % Inputs:
    %   cams    - struct array of camera parameters (K, R world-to-camera)
    %   imgSize - Nx3 array of per-image sizes
    %
    % Outputs:
    %   thetaMin, thetaMax - azimuth bounds (radians)
    %   heightMin, heightMax - height bounds (normalized plane units)

    arguments
        cams struct
        imgSize (:, 3) {mustBeNumeric}
    end

    rays = reshape(imageRays(cams, imgSize), 3, []);
    [thetaMin, thetaMax] = bounds(atan2(rays(1, :), rays(3, :)));
    [heightMin, heightMax] = bounds(rays(2, :) ./ hypot(rays(1, :), rays(3, :)));
end

function [thetaMin, thetaMax, phiMin, phiMax] = sphericalBounds(cams, imgSize)
    % SPHERICALBOUNDS Spherical bounds over all cameras.
    %   [thetaMin, thetaMax, phiMin, phiMax] = sphericalBounds(cams, imgSize)
    %
    % Inputs:
    %   cams    - struct array of camera parameters (K, R world-to-camera)
    %   imgSize - Nx3 array of per-image sizes
    %
    % Outputs:
    %   thetaMin, thetaMax - azimuth bounds (radians)
    %   phiMin, phiMax - elevation bounds (radians)

    arguments
        cams struct
        imgSize (:, 3) {mustBeNumeric}
    end

    rays = reshape(imageRays(cams, imgSize), 3, []);
    [thetaMin, thetaMax] = bounds(atan2(rays(1, :), rays(3, :)));
    [phiMin, phiMax] = bounds(atan2(rays(2, :), hypot(rays(1, :), rays(3, :))));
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

    % Bounds must not wrap at +/-180 deg
    [thetaMin, thetaMax] = sphericalBounds(moveSeamToGap(cams, imgSize), imgSize);

    if thetaMax - thetaMin >= pi
        Rview = Rfallback;
        return
    end

    Rview = viewToward(cams, imgSize);
end

function Rview = viewToward(cams, imgSize, pitch)
    % VIEWTOWARD View without roll towards the middle azimuth of the panorama.
    %   Rview = viewToward(cams, imgSize) looks at the middle elevation as well.
    %   Rview = viewToward(cams, imgSize, pitch) looks up or down by a set angle.
    %
    % Inputs:
    %   cams    - struct array of camera parameters (K, R world-to-camera)
    %   imgSize - Nx3 array of per-image sizes
    %   pitch   - elevation in radians, positive: down (default: middle)
    %
    % Output:
    %   Rview   - 3x3 world->view rotation

    arguments
        cams struct
        imgSize (:, 3) {mustBeNumeric}
        pitch (1, 1) double = NaN
    end

    % Bounds must not wrap at +/-180 deg. The returned view is expressed in the
    % original world frame: undo the azimuth shift through the first camera.
    shifted = moveSeamToGap(cams, imgSize);
    [thetaMin, thetaMax, phiMin, phiMax] = sphericalBounds(shifted, imgSize);

    t = (thetaMin + thetaMax) / 2; p = (phiMin + phiMax) / 2;
    if ~isnan(pitch), p = pitch; end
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
