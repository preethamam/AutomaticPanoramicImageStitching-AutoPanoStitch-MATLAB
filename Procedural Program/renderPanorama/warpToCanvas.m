function [rgb, weight] = warpToCanvas(image, canvas, i, x, y, options)
    %WARPTOCANVAS Warp one image to a rectangular part of the panorama canvas.
    %
    % Syntax
    %   [rgb, weight] = warpToCanvas(image, canvas, i, x, y)
    %   [rgb, weight] = warpToCanvas(..., Name, Value)
    %
    % Description
    %   Projects every canvas pixel into the image and interpolates its color in
    %   one pass. On the GPU the pass is a single kernel (arrayfun), which needs no
    %   temporary arrays. The CPU runs the same formulas on whole matrices.
    %
    % Inputs
    %   image  - Source image, h-by-w-by-3 or h-by-w. It may be a reduced copy of
    %            image i. [] returns the weights only.
    %   canvas - Canvas struct from panoramaCanvas.
    %   i      - Image index in the canvas.
    %   x, y   - Canvas columns and rows (vectors, 1-based, fractions allowed).
    %
    % Name-Value options
    %   'UseGPU'  - true: compute on the current GPU. Default: true if image is a
    %               gpuArray.
    %   'Feather' - true: weights fall from the image center to its edges
    %               (default) | false: view angle only.
    %   'Extend'  - true: repeat the edge colors outside the image | false: black
    %               (default).
    %
    % Outputs
    %   rgb    - numel(y)-by-numel(x)-by-3 single colors in [0,1].
    %   weight - numel(y)-by-numel(x) single weights: 0 outside the image, at
    %            least 1e-4 inside.
    %
    % See also: panoramaCanvas, blendTile, arrayfun

    arguments
        image (:, :, :) {mustBeNumeric}
        canvas (1, 1) struct
        i (1, 1) double {mustBeInteger, mustBePositive}
        x (1, :) double
        y (1, :) double
        options.UseGPU (1, 1) logical = isgpuarray(image)
        options.Feather (1, 1) logical = true
        options.Extend (1, 1) logical = false
    end

    M = canvas.toImage(:, :, i);

    if strcmp(canvas.surface, 'flat')
        % Positions relative to the image center keep the digits that single
        % precision would lose on large canvases. The center must not depend on
        % x and y: tiles have to agree at their borders.
        center = M \ [canvas.imageSizes(i, 2) / 2; canvas.imageSizes(i, 1) / 2; 1];
        center = center(1:2) / center(3);
        M = M * [1, 0, center(1); 0, 1, center(2); 0, 0, 1];
        M = M / abs(M(3, 3));
        canvas.origin = canvas.origin - center';
    end

    [sx, cx, cy, sy, cz, visible] = canvasRays(canvas, x, y, options.UseGPU);
    M = single(M);
    [m11, m21, m31, m12, m22, m32, m13, m23, m33] = deal(M(1), M(2), M(3), M(4), M(5), M(6), M(7), M(8), M(9));
    h = single(canvas.imageSizes(i, 1)); w = single(canvas.imageSizes(i, 2));
    halfH = max(h - 1, 1) / 2; halfW = max(w - 1, 1) / 2;
    feather = options.Feather; extend = options.Extend;
    anglePower = single(canvas.anglePower);
    minDepth = single(1e-6); minWeight = single(1e-4);

    if options.UseGPU
        [sx, cx, cy, sy, cz] = deal(gpuArray(sx), gpuArray(cx), gpuArray(cy), gpuArray(sy), gpuArray(cz));
        if ~isempty(image), image = gpuArray(image); end
    end

    if isempty(image)
        rgb = [];

        if options.UseGPU
            weight = arrayfun(@weightAt, sx, cx, cy, sy, cz);
        else
            weight = weightAt(sx, cx, cy, sy, cz);
        end

        if ~isempty(visible), weight = weight .* visible; end
        return
    end

    if size(image, 3) == 1, image = repmat(image, 1, 1, 3); end

    % The image can be smaller than image i: scale the positions
    [hs, ws, ~] = size(image);
    scaleV = single(hs) / h; scaleU = single(ws) / w;
    lastRow = single(hs - 1); lastCol = single(ws - 1);
    toUnit = single(1);

    if isinteger(image)
        toUnit = 1 / single(intmax(underlyingType(image)));
    end

    if options.UseGPU
        [r, g, b, weight] = arrayfun(@colorAt, sx, cx, cy, sy, cz);
        rgb = cat(3, r, g, b);
    else
        [rgb, weight] = colorsOnCPU();
    end

    if ~isempty(visible), weight = weight .* visible; end

    function [u, v, weight] = project(sx, cx, cy, sy, cz)
        % PROJECT Image position and weight of canvas pixels.
        %   [u, v, weight] = project(sx, cx, cy, sy, cz) works on scalars inside
        %   arrayfun and on matrices with implicit expansion.
        %
        % Inputs:
        %   sx, cx, cy, sy, cz - ray factors from canvasRays
        %
        % Outputs:
        %   u, v   - image column and row
        %   weight - blending weight, 0 outside the image
        X = sx .* cy; Z = cx .* cy + cz;
        depth = m31 .* X + m32 .* sy + m33 .* Z;
        inside = depth > minDepth;
        depth = max(depth, minDepth);
        u = (m11 .* X + m12 .* sy + m13 .* Z) ./ depth;
        v = (m21 .* X + m22 .* sy + m23 .* Z) ./ depth;
        inside = inside & u >= 1 & u <= w & v >= 1 & v <= h;
        weight = single(inside);

        if anglePower == 2 % much faster than a general power
            weight = weight .* (depth .* depth ./ (X .* X + sy .* sy + Z .* Z));
        elseif anglePower > 0
            weight = weight .* (depth ./ sqrt(X .* X + sy .* sy + Z .* Z)) .^ anglePower;
        end

        if feather
            weight = weight .* (1 - abs(u - halfW - 1) ./ halfW) .* (1 - abs(v - halfH - 1) ./ halfH);
        end

        weight = max(weight, minWeight) .* single(inside);
    end

    function weight = weightAt(sx, cx, cy, sy, cz)
        % WEIGHTAT Weight of canvas pixels, without colors.
        %   weight = weightAt(sx, cx, cy, sy, cz)
        %
        % Inputs:
        %   sx, cx, cy, sy, cz - ray factors from canvasRays
        %
        % Outputs:
        %   weight - blending weight, 0 outside the image
        [~, ~, weight] = project(sx, cx, cy, sy, cz);
    end

    function [r, g, b, weight] = colorAt(sx, cx, cy, sy, cz)
        % COLORAT Color and weight of one canvas pixel (GPU kernel).
        %   [r, g, b, weight] = colorAt(sx, cx, cy, sy, cz). Keep the image reads
        %   in this form: arrayfun is about 5 times slower when the channel is a
        %   variable or the reads are moved to another function.
        %
        % Inputs:
        %   sx, cx, cy, sy, cz - ray factors from canvasRays (scalars)
        %
        % Outputs:
        %   r, g, b - bilinear color in [0,1]
        %   weight  - blending weight, 0 outside the image
        [u, v, weight] = project(sx, cx, cy, sy, cz);
        r = single(0); g = r; b = r;

        if weight > 0 || extend
            u = min(max((u - 0.5) * scaleU + 0.5, 1), lastCol + 1);
            v = min(max((v - 0.5) * scaleV + 0.5, 1), lastRow + 1);
            col = max(min(floor(u), lastCol), 1); row = max(min(floor(v), lastRow), 1);
            u = u - col; v = v - row;
            w00 = (1 - u) * (1 - v) * toUnit; w10 = (1 - u) * v * toUnit;
            w01 = u * (1 - v) * toUnit; w11 = u * v * toUnit;
            r = w00 * single(image(row, col, 1)) + w10 * single(image(row + 1, col, 1)) + ...
                w01 * single(image(row, col + 1, 1)) + w11 * single(image(row + 1, col + 1, 1));
            g = w00 * single(image(row, col, 2)) + w10 * single(image(row + 1, col, 2)) + ...
                w01 * single(image(row, col + 1, 2)) + w11 * single(image(row + 1, col + 1, 2));
            b = w00 * single(image(row, col, 3)) + w10 * single(image(row + 1, col, 3)) + ...
                w01 * single(image(row, col + 1, 3)) + w11 * single(image(row + 1, col + 1, 3));
        end

    end

    function [rgb, weight] = colorsOnCPU()
        % COLORSONCPU Colors and weights of all canvas pixels, without a GPU.
        %   [rgb, weight] = colorsOnCPU() uses the same formulas as colorAt.
        %
        % Outputs:
        %   rgb    - bilinear colors in [0,1]
        %   weight - blending weights, 0 outside the image
        [u, v, weight] = project(sx, cx, cy, sy, cz);
        rgb = zeros([size(weight), 3], 'single');
        shown = true(size(weight));
        if ~extend, shown = weight > 0; end
        if ~any(shown, 'all'), return; end

        u = min(max((u(shown) - 0.5) * scaleU + 0.5, 1), lastCol + 1);
        v = min(max((v(shown) - 0.5) * scaleV + 0.5, 1), lastRow + 1);
        col = max(min(floor(u), lastCol), 1); row = max(min(floor(v), lastRow), 1);
        u = u - col; v = v - row;
        first = double(row) + (double(col) - 1) * hs; % linear index, too large for single

        for channel = 1:3
            k = first + (channel - 1) * hs * ws;
            layer = zeros(size(weight), 'single');
            layer(shown) = ((1 - u) .* ((1 - v) .* single(image(k)) + v .* single(image(k + 1))) + ...
                u .* ((1 - v) .* single(image(k + hs)) + v .* single(image(k + hs + 1)))) * toUnit;
            rgb(:, :, channel) = layer;
        end

    end

end

function [sx, cx, cy, sy, cz, visible] = canvasRays(canvas, x, y, useGPU)
    % CANVASRAYS Viewing rays of canvas pixels, split into row and column factors.
    %   [sx, cx, cy, sy, cz, visible] = canvasRays(canvas, x, y, useGPU). The ray
    %   of a pixel is [sx*cy; sy; cx*cy + cz], so that sines and cosines are
    %   computed once per row and column. Only round surfaces need a value of cz
    %   for every pixel. See raysToSurface for the projections.
    %
    % Inputs:
    %   canvas - canvas struct (see panoramaCanvas)
    %   x, y   - canvas columns and rows (vectors)
    %   useGPU - true: compute the matrices of round surfaces on the GPU
    %
    % Outputs:
    %   sx, cx     - 1-by-numel(x) single row vectors
    %   cy, sy, cz - numel(y)-by-1 single column vectors; on a transposed canvas
    %                rows and columns change places. cz is a numel(y)-by-numel(x)
    %                matrix on round surfaces.
    %   visible    - numel(y)-by-numel(x) single mask, 0 outside a round surface;
    %                [] if everything is visible

    arguments
        canvas (1, 1) struct
        x (1, :) double
        y (:, 1) double
        useGPU (1, 1) logical
    end

    a = canvas.origin(1) + (x - 1) / canvas.scale(1);
    b = canvas.origin(2) + (y - 1) / canvas.scale(2);
    if canvas.transposed, [a, b] = deal(b, a); end
    cz = zeros(size(b));
    visible = [];

    switch canvas.surface
        case 'sphere' % a: azimuth, b: latitude
            sx = sin(a); cx = cos(a); cy = cos(b); sy = sin(b);
        case 'cylinder' % a: azimuth, b: height
            sx = sin(a); cx = cos(a); cy = ones(size(b)); sy = b;
        case 'mercator' % a: azimuth, b: stretched latitude
            sx = sin(a); cx = cos(a); cy = sech(b); sy = tanh(b);
        case 'vedutismo' % cylinder seen from the opposite side of its wall
            sx = a; cx = 1 - a .^ 2 / 4; cy = ones(size(b)); sy = b;
        case {'plane', 'flat'} % position on the plane z = 1
            sx = a; cx = ones(size(a)); cy = ones(size(b)); sy = b;
        case 'stereographic' % plane seen from the opposite pole
            sx = 2 * a; cx = 1 - a .^ 2; cy = ones(size(b)); sy = 2 * b; cz = -b .^ 2;
        case {'fisheye', 'orthographic'}
            % Outside the circle the ray stays at its edge, so that the colors
            % continue smoothly for the blending
            sx = a; cx = zeros(size(a)); cy = ones(size(b)); sy = b;
            if useGPU, a = gpuArray(a); b = gpuArray(b); end
            distance = hypot(a, b);

            if strcmp(canvas.surface, 'fisheye')
                angle = max(min(distance, canvas.limit), 1e-9);
                cz = max(distance, 1e-9) .* cot(angle);
                visible = single(distance <= canvas.limit);
            else
                cz = sqrt(max(1 - distance .^ 2, 0));
                visible = single(distance <= 1);
            end

        otherwise
            error('warpToCanvas:Surface', 'Unknown canvas surface: %s', canvas.surface);
    end

    sx = single(sx); cx = single(cx); cy = single(cy); sy = single(sy); cz = single(cz);
end
