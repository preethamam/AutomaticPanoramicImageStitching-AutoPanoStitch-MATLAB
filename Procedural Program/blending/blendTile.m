function [tile, limits] = blendTile(plan, rowLimits, colLimits)
    %BLENDTILE Blend a rectangular part of the panorama.
    %
    % Syntax
    %   [tile, limits] = blendTile(plan, rowLimits, colLimits)
    %
    % Description
    %   Multi-band tiles also work on the pixels around them that the pyramid
    %   filters can reach. Tiles therefore join without a visible border, and the
    %   tile size does not change the result. Images are blended one at a time, so
    %   memory depends on the tile and not on the number of images.
    %
    % Inputs
    %   plan      - Struct from blendPanorama with the fields images, canvas,
    %               coverage, gains, seams, method, policy, bands, sigma,
    %               featherBase, background and useGPU.
    %   rowLimits - [first last] canvas row of the tile.
    %   colLimits - [first last] canvas column of the tile.
    %
    % Outputs
    %   tile   - Blended h-by-w-by-3 uint8 tile in CPU memory.
    %   limits - [firstRow lastRow firstCol lastCol] of the covered canvas pixels,
    %            [] if no image is visible.
    %
    % See also: blendPanorama, findSeams, warpToCanvas

    arguments
        plan (1, 1) struct
        rowLimits (1, 2) double {mustBeInteger, mustBePositive}
        colLimits (1, 2) double {mustBeInteger, mustBePositive}
    end

    like = single(0);
    if plan.useGPU, like = gpuArray(like); end

    if ismember(plan.method, {'seams', 'smooth'})
        [rgb, covered] = blendBands(plan, rowLimits, colLimits, like);
    else
        [rgb, covered] = blendPixels(plan, rowLimits, colLimits, like);
    end

    tile = uint8(255 * rgb); % rounds and limits to 0 ... 255

    if plan.background > 0
        tile = tile + plan.background * uint8(~covered);
    end

    tile = gather(tile);
    rows = gather(any(covered, 2)); cols = gather(any(covered, 1));
    limits = [];

    if any(rows)
        limits = [find(rows, 1), find(rows, 1, 'last'), find(cols, 1), find(cols, 1, 'last')] + ...
            [rowLimits([1 1]), colLimits([1 1])] - 1;
    end

end

function [rgb, covered] = blendPixels(plan, rowLimits, colLimits, like)
    % BLENDPIXELS Blend each pixel on its own: 'linear' or one image per pixel.
    %   [rgb, covered] = blendPixels(plan, rowLimits, colLimits, like)
    %
    % Inputs:
    %   plan                 - see blendTile
    %   rowLimits, colLimits - see blendTile
    %   like                 - single scalar or gpuArray scalar, sets the device
    %
    % Outputs:
    %   rgb     - h-by-w-by-3 single colors, 0 outside the images
    %   covered - h-by-w logical, true where at least one image is visible

    arguments
        plan (1, 1) struct
        rowLimits (1, 2) double
        colLimits (1, 2) double
        like (1, 1) {mustBeNumeric}
    end

    top = rowLimits(1) - 1; left = colLimits(1) - 1;
    h = rowLimits(2) - top; w = colLimits(2) - left;
    boxes = coveredBoxes(plan.coverage, rowLimits, colLimits);
    rgb = zeros(h, w, 3, 'like', like);
    total = zeros(h, w, 'like', like); % sum of the weights, or the best weight
    averaged = strcmp(plan.method, 'linear');
    feather = averaged || ~strcmp(plan.policy, 'maxangle');

    for i = find(boxes(:, 1) > 0)'
        x = boxes(i, 3):boxes(i, 4); y = boxes(i, 1):boxes(i, 2);
        rows = y - top; cols = x - left;
        [color, weight] = warpToCanvas(plan.images{i}, plan.canvas, i, x, y, 'UseGPU', plan.useGPU, 'Feather', feather);
        color = color .* reshape(plan.gains(i, :), 1, 1, 3);
        sofar = total(rows, cols);

        if averaged
            rgb(rows, cols, :) = rgb(rows, cols, :) + color .* weight;
            total(rows, cols) = sofar + weight;
            continue
        end

        switch plan.policy
            case 'last'
                take = weight > 0;
            case 'first'
                take = weight > 0 & sofar == 0;
            otherwise % 'maxangle' and 'maxweight'
                take = weight > sofar;
        end

        rgb(rows, cols, :) = color .* take + rgb(rows, cols, :) .* ~take;
        total(rows, cols) = weight .* take + sofar .* ~take;
    end

    covered = total > 0;
    if averaged, rgb = rgb ./ max(total, realmin('single')); end
end

function [rgb, covered] = blendBands(plan, rowLimits, colLimits, like)
    % BLENDBANDS Multi-band blending with a Laplacian pyramid.
    %   [rgb, covered] = blendBands(plan, rowLimits, colLimits, like)
    %   'seams' takes each pixel from the image that findSeams chose, 'smooth'
    %   from the weighted average of all images.
    %
    % Inputs:
    %   plan                 - see blendTile
    %   rowLimits, colLimits - see blendTile
    %   like                 - single scalar or gpuArray scalar, sets the device
    %
    % Outputs:
    %   rgb     - h-by-w-by-3 single colors, 0 outside the images
    %   covered - h-by-w logical, true where at least one image is visible

    arguments
        plan (1, 1) struct
        rowLimits (1, 2) double
        colLimits (1, 2) double
        like (1, 1) {mustBeNumeric}
    end

    bySeams = strcmp(plan.method, 'seams');
    bands = plan.bands; sigma = plan.sigma;
    [margin, unit] = pyramidMargin(bands, sigma); % boxes start on multiples of unit so that all bands line up

    % Tile with margins: rows top+1 ... top+h, columns left+1 ... left+w
    top = max(0, floor((rowLimits(1) - 1 - margin) / unit) * unit);
    left = max(0, floor((colLimits(1) - 1 - margin) / unit) * unit);
    h = ceil(min(rowLimits(2) + margin, plan.canvas.size(1)) / unit) * unit - top;
    w = ceil(min(colLimits(2) + margin, plan.canvas.size(2)) / unit) * unit - left;

    boxes = coveredBoxes(plan.coverage, top + [1 h], left + [1 w]) - [top top left left];
    near = find(boxes(:, 1) > 0)';

    % ---- Image shown at each pixel, or sum of the weights ----
    total = zeros(h, w, 'like', like);
    labels = zeros([h, w] * bySeams, 'like', cast(like, 'uint16'));
    if bySeams, wanted = cast(plan.seams.labels, 'like', labels); end

    for i = near
        rows = boxes(i, 1):boxes(i, 2); cols = boxes(i, 3):boxes(i, 4);
        [~, weight] = warpToCanvas([], plan.canvas, i, left + cols, top + rows, 'UseGPU', plan.useGPU);

        if bySeams
            [total(rows, cols), labels(rows, cols)] = betterLabel(total(rows, cols), labels(rows, cols), ...
                weight, i, wanted, plan.seams.x, plan.seams.y, left + cols, top + rows);
        else
            total(rows, cols) = total(rows, cols) + weight;
        end

    end

    covered = total > 0;

    % ---- Multi-band blending, one image at a time ----
    num = cell(1, bands); den = cell(1, bands);

    for l = 1:bands
        num{l} = zeros(h / 2 ^ (l - 1), w / 2 ^ (l - 1), 3, 'like', like);
        if bySeams, den{l} = zeros(h / 2 ^ (l - 1), w / 2 ^ (l - 1), 'like', like); end
    end

    gap = 3 * unit; % reach of a weight through the pyramid

    for i = near
        box = boxes(i, :);

        if bySeams && ~plan.featherBase % only the part of the image that is used
            own = labels(box(1):box(2), box(3):box(4)) == i;
            r = gather(any(own, 2)); c = gather(any(own, 1));
            if ~any(r), continue; end
            box = [box(1) + find(r, 1) - 1, box(1) + find(r, 1, 'last') - 1, ...
                box(3) + find(c, 1) - 1, box(3) + find(c, 1, 'last') - 1];
        end

        r0 = max(0, floor((box(1) - 1 - gap) / unit) * unit); r1 = min(h, ceil((box(2) + gap) / unit) * unit);
        c0 = max(0, floor((box(3) - 1 - gap) / unit) * unit); c1 = min(w, ceil((box(4) + gap) / unit) * unit);
        rows = r0 + 1:r1; cols = c0 + 1:c1;

        [G, weight] = warpToCanvas(plan.images{i}, plan.canvas, i, left + cols, top + rows, ...
            'UseGPU', plan.useGPU, 'Extend', bySeams);
        G = G .* reshape(plan.gains(i, :), 1, 1, 3);
        baseWeight = [];

        if bySeams

            if ~isempty(plan.seams.maps)
                G = G .* sampleClamped(plan.seams.maps(:, :, i), plan.seams.xBlock, plan.seams.yBlock, ...
                    left + cols, top + rows, like);
            end

            if plan.featherBase, baseWeight = weight; end
            weight = cast(labels(rows, cols) == i, 'like', like);
        else
            weight = weight ./ max(total(rows, cols), 1e-8);
        end

        for l = 1:bands
            rl = r0 / 2 ^ (l - 1) + (1:size(G, 1)); cl = c0 / 2 ^ (l - 1) + (1:size(G, 2));

            if l < bands
                next = pyramidDown(G, 'replicate', sigma);
                num{l}(rl, cl, :) = addDetail(num{l}(rl, cl, :), G, next, weight, sigma);
            else
                if ~isempty(baseWeight), weight = baseWeight; end
                num{l}(rl, cl, :) = num{l}(rl, cl, :) + G .* weight;
            end

            if bySeams, den{l}(rl, cl) = den{l}(rl, cl) + weight; end

            if l < bands
                G = next;
                weight = pyramidDown(weight, 0, sigma);
                if ~isempty(baseWeight), baseWeight = pyramidDown(baseWeight, 0, sigma); end
            end

        end

    end

    clear G next weight baseWeight total labels own

    % ---- Collapse the pyramid ----
    for l = bands:-1:1
        band = num{l}; num{l} = [];
        if bySeams, band = band ./ max(den{l}, realmin('single')); den{l} = []; end
        if l < bands, band = band + pyramidUp(rgb, sigma); end
        rgb = band;
    end

    % Without the margins
    rows = (rowLimits(1):rowLimits(2)) - top; cols = (colLimits(1):colLimits(2)) - left;
    covered = covered(rows, cols);
    rgb = rgb(rows, cols, :) .* covered;
end

function [best, labels] = betterLabel(best, labels, weight, i, wanted, xL, yL, x, y)
    % BETTERLABEL Give pixels to image i where its label score is the highest.
    %   [best, labels] = betterLabel(best, labels, weight, i, wanted, xL, yL, x, y)
    %   enlarges the seams with a straight border instead of steps.
    %
    % Inputs:
    %   best   - best score so far, h-by-w single
    %   labels - image index of the best score, h-by-w uint16
    %   weight - blending weight of image i; decides pixels that no label covers
    %   i      - image index
    %   wanted - reduced label image from findSeams
    %   xL, yL - canvas columns and rows of the reduced labels
    %   x, y   - canvas columns and rows of the h-by-w pixels
    %
    % Outputs:
    %   best, labels - updated inputs

    arguments
        best (:, :) {mustBeNumeric}
        labels (:, :) {mustBeNumeric}
        weight (:, :) {mustBeNumeric}
        i (1, 1) double
        wanted (:, :) {mustBeNumeric}
        xL (1, :) double
        yL (1, :) double
        x (1, :) double
        y (1, :) double
    end

    if ~isgpuarray(best)
        score = (sampleClamped(wanted == i, xL, yL, x, y, single(0)) + 1e-3 * weight) .* (weight > 0);
        take = score > best;
        best(take) = score(take); labels(take) = i;
        return
    end

    % Position between the reduced labels: before + fraction
    [hL, wL] = size(wanted);
    r = min(max((y(:) - yL(1)) / max(yL(end) - yL(1), 1) * (hL - 1), 0), hL - 1);
    c = min(max((x - xL(1)) / max(xL(end) - xL(1), 1) * (wL - 1), 0), wL - 1);
    r0 = min(floor(r), max(hL - 2, 0)); c0 = min(floor(c), max(wL - 2, 0));
    index = uint16(i); downStep = double(hL > 1); rightStep = double(wL > 1);
    [best, labels] = arrayfun(@compare, best, labels, weight, gpuArray(single(r0 + 1)), gpuArray(single(r - r0)), ...
        gpuArray(single(c0 + 1)), gpuArray(single(c - c0)));

    function [best, label] = compare(best, label, weight, row, fr, col, fc)
        % COMPARE Score of one pixel (GPU kernel).
        %   [best, label] = compare(best, label, weight, row, fr, col, fc)
        %
        % Inputs:
        %   best, label, weight - values of the pixel
        %   row, col            - reduced label before the pixel
        %   fr, fc              - distance to it in [0,1]
        %
        % Outputs:
        %   best, label - updated values
        if weight > 0
            score = (1 - fc) * ((1 - fr) * single(wanted(row, col) == index) + ...
                fr * single(wanted(row + downStep, col) == index)) + ...
                fc * ((1 - fr) * single(wanted(row, col + rightStep) == index) + ...
                fr * single(wanted(row + downStep, col + rightStep) == index)) + single(1e-3) * weight;

            if score > best
                best = score; label = index;
            end

        end

    end

end

function total = addDetail(total, G, next, weight, sigma)
    % ADDDETAIL Add the weighted detail that one image has in one band.
    %   total = addDetail(total, G, next, weight, sigma) is the same as
    %   total + (G - pyramidUp(next, sigma)) .* weight, in one GPU pass.
    %
    % Inputs:
    %   total  - sum over the previous images, h-by-w-by-3
    %   G      - image at this band, h-by-w-by-3
    %   next   - image at the next band, half the size
    %   weight - h-by-w weights
    %   sigma  - filter choice, see pyramidDown
    %
    % Outputs:
    %   total - updated sum

    arguments
        total (:, :, 3) {mustBeNumeric}
        G (:, :, 3) {mustBeNumeric}
        next (:, :, 3) {mustBeNumeric}
        weight (:, :) {mustBeNumeric}
        sigma (1, 1) double {mustBeNonnegative}
    end

    if sigma > 0 || ~isgpuarray(G)
        total = total + (G - pyramidUp(next, sigma)) .* weight;
        return
    end

    [lastRow, lastCol, ~] = size(next);
    y = gpuArray(single(1:2 * lastRow))'; x = gpuArray(single(1:2 * lastCol));
    [r, g, b] = arrayfun(@detail, y, x, weight);
    total = cat(3, r, g, b);

    function [r, g, b] = detail(row, col, w)
        % DETAIL Updated sum of one pixel (GPU kernel).
        %   [r, g, b] = detail(row, col, w). Literal channel numbers make the
        %   array reads much faster than a variable.
        %
        % Inputs:
        %   row, col - pixel position
        %   w        - weight of the pixel
        %
        % Outputs:
        %   r, g, b - updated sums
        r = total(row, col, 1); g = total(row, col, 2); b = total(row, col, 3);

        if w ~= 0
            i = ceil(row / 2); j = ceil(col / 2);
            i0 = max(i - 1, 1); i2 = min(i + 1, lastRow); j0 = max(j - 1, 1); j2 = min(j + 1, lastCol);
            a0 = single(0.125); a1 = single(0.75); a2 = a0; % odd positions: [1 6 1] / 8
            if 2 * i == row, a0 = single(0); a1 = single(0.5); a2 = a1; end % between two samples
            b0 = single(0.125); b1 = single(0.75); b2 = b0;
            if 2 * j == col, b0 = single(0); b1 = single(0.5); b2 = b1; end
            r = r + w * (G(row, col, 1) - (b0 * (a0 * next(i0, j0, 1) + a1 * next(i, j0, 1) + a2 * next(i2, j0, 1)) + ...
                b1 * (a0 * next(i0, j, 1) + a1 * next(i, j, 1) + a2 * next(i2, j, 1)) + ...
                b2 * (a0 * next(i0, j2, 1) + a1 * next(i, j2, 1) + a2 * next(i2, j2, 1))));
            g = g + w * (G(row, col, 2) - (b0 * (a0 * next(i0, j0, 2) + a1 * next(i, j0, 2) + a2 * next(i2, j0, 2)) + ...
                b1 * (a0 * next(i0, j, 2) + a1 * next(i, j, 2) + a2 * next(i2, j, 2)) + ...
                b2 * (a0 * next(i0, j2, 2) + a1 * next(i, j2, 2) + a2 * next(i2, j2, 2))));
            b = b + w * (G(row, col, 3) - (b0 * (a0 * next(i0, j0, 3) + a1 * next(i, j0, 3) + a2 * next(i2, j0, 3)) + ...
                b1 * (a0 * next(i0, j, 3) + a1 * next(i, j, 3) + a2 * next(i2, j, 3)) + ...
                b2 * (a0 * next(i0, j2, 3) + a1 * next(i, j2, 3) + a2 * next(i2, j2, 3))));
        end

    end

end

function B = pyramidDown(A, pad, sigma)
    % PYRAMIDDOWN Blur and halve the size.
    %   B = pyramidDown(A, pad, sigma)
    %
    % Inputs:
    %   A     - image or weight map with an even number of rows and columns
    %   pad   - border handling: 'replicate' or a constant (constant only for sigma = 0)
    %   sigma - 0: 5-tap binomial filter | otherwise: Gaussian filter
    %
    % Outputs:
    %   B - filtered array of half the size

    arguments
        A (:, :, :) {mustBeNumeric}
        pad
        sigma (1, 1) double {mustBeNonnegative}
    end

    if sigma > 0
        B = imresize(imgaussfilt(A, sigma, 'Padding', 'replicate'), 0.5, 'bilinear');
        return
    end

    if isgpuarray(A) && size(A, 3) == 3 && isequal(pad, 'replicate')
        B = pyramidDownColor(A);
        return
    end

    k = [1 4 6 4 1] / 16;
    B = imfilter(A, k, pad);
    B = imfilter(B(:, 1:2:end, :), k', pad);
    B = B(1:2:end, :, :);
end

function B = pyramidDownColor(A)
    % PYRAMIDDOWNCOLOR Binomial filter of pyramidDown for color images on the GPU.
    %   B = pyramidDownColor(A) computes only the pixels that are kept.
    %
    % Inputs:
    %   A - h-by-w-by-3 gpuArray with an even number of rows and columns
    %
    % Outputs:
    %   B - filtered array of half the size

    arguments
        A (:, :, 3) {mustBeNumeric}
    end

    [h, w, ~] = size(A);
    h = single(h); w = single(w);
    [r, g, b] = arrayfun(@blur, gpuArray(single(1:2:h))', gpuArray(single(1:2:w)));
    B = cat(3, r, g, b);

    function [r, g, b] = blur(i, j)
        % BLUR Filtered value at one pixel (GPU kernel).
        %   [r, g, b] = blur(i, j)
        %
        % Inputs:
        %   i, j - row and column in A
        %
        % Outputs:
        %   r, g, b - weighted mean of the 5-by-5 neighborhood
        i1 = max(i - 2, 1); i2 = max(i - 1, 1); i4 = min(i + 1, h); i5 = min(i + 2, h);
        r = single(0); g = r; b = r;

        for step = -2:2
            col = min(max(j + step, 1), w);
            k = single(6 / 256);
            if step == -2 || step == 2, k = single(1 / 256); end
            if step == -1 || step == 1, k = single(4 / 256); end
            r = r + k * (A(i1, col, 1) + A(i5, col, 1) + 4 * (A(i2, col, 1) + A(i4, col, 1)) + 6 * A(i, col, 1));
            g = g + k * (A(i1, col, 2) + A(i5, col, 2) + 4 * (A(i2, col, 2) + A(i4, col, 2)) + 6 * A(i, col, 2));
            b = b + k * (A(i1, col, 3) + A(i5, col, 3) + 4 * (A(i2, col, 3) + A(i4, col, 3)) + 6 * A(i, col, 3));
        end

    end

end

function B = pyramidUp(A, sigma)
    % PYRAMIDUP Double the size with the filter that matches pyramidDown.
    %   B = pyramidUp(A, sigma)
    %
    % Inputs:
    %   A     - image
    %   sigma - 0: 5-tap binomial filter | otherwise: bilinear interpolation
    %
    % Outputs:
    %   B - array of twice the size

    arguments
        A (:, :, :) {mustBeNumeric}
        sigma (1, 1) double {mustBeNonnegative}
    end

    if sigma > 0
        B = imresize(A, 2, 'bilinear');
        return
    end

    % Even samples: [1 6 1] / 8, odd samples: the mean of two neighbors
    [h, w, c] = size(A);
    A = A([1, 1:h, h], :, :);
    B = zeros(2 * h, w, c, 'like', A);
    B(1:2:end, :, :) = (A(1:h, :, :) + 6 * A(2:h + 1, :, :) + A(3:h + 2, :, :)) / 8;
    B(2:2:end, :, :) = (A(2:h + 1, :, :) + A(3:h + 2, :, :)) / 2;
    A = B(:, [1, 1:w, w], :);
    B = zeros(2 * h, 2 * w, c, 'like', A);
    B(:, 1:2:end, :) = (A(:, 1:w, :) + 6 * A(:, 2:w + 1, :) + A(:, 3:w + 2, :)) / 8;
    B(:, 2:2:end, :) = (A(:, 2:w + 1, :) + A(:, 3:w + 2, :)) / 2;
end
