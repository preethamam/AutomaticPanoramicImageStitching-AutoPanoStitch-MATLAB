function seams = findSeams(images, canvas, coverage, gains, opts, useGPU)
    %FINDSEAMS Choose the image shown at each canvas pixel by graph cuts.
    %
    % Syntax
    %   seams = findSeams(images, canvas, coverage, gains, opts, useGPU)
    %
    % Description
    %   Works at a reduced scale, like the OpenCV stitcher:
    %     1. Warp the images at about 0.1 MP per image.
    %     2. Optionally even out brightness with one gain per image block.
    %     3. Cut each overlap where the images agree best (minimum cut).
    %   Parallax and moving objects then do not appear twice.
    %
    % Inputs
    %   images   - 1-by-N or N-by-1 cell array of source images.
    %   canvas   - Canvas struct from panoramaCanvas.
    %   coverage - Struct from canvasCoverage.
    %   gains    - N-by-3 gains per image and color channel.
    %   opts     - Struct with the fields:
    %                blockGains - true: one gain per image block | false: off
    %                sigmaN     - noise standard deviation of the block gains
    %                sigmag     - gain standard deviation of the block gains
    %   useGPU   - true: warp on the current GPU.
    %
    % Outputs
    %   seams - Struct with the fields
    %             labels         - reduced canvas, index of the image to show (0: none)
    %             x, y           - canvas columns and rows of the label pixels
    %             maps           - blocksY-by-blocksX-by-N gains, [] without block gains
    %             xBlock, yBlock - canvas columns and rows of the block centers
    %
    % See also: blendPanorama, blendTile, maxflow

    arguments
        images cell
        canvas (1, 1) struct
        coverage (1, 1) struct
        gains (:, 3) {mustBeNumeric}
        opts (1, 1) struct
        useGPU (1, 1) logical
    end

    N = numel(images);
    H = canvas.size(1); W = canvas.size(2);
    boxes = coveredBoxes(coverage, [1 H], [1 W]);
    visible = find(boxes(:, 1) > 0)';
    footprint = reshape(mean(coverage.mask, [1 2]), 1, []) * H * W; % canvas pixels

    % ---- Warp at the seam scale ----
    seamPixels = 1e5; % per image
    maxCanvasPixels = 2e6; % whole canvas
    s = min([1, sqrt(seamPixels / median([footprint(visible), Inf(1, isempty(visible))])), sqrt(maxCanvasPixels / (H * W))]);
    hs = max(1, round(H * s)); ws = max(1, round(W * s));
    x = ((1:ws) - 0.5) * W / ws + 0.5; % canvas position of the small pixels
    y = ((1:hs) - 0.5) * H / hs + 0.5;
    layers = repmat(struct('rows', [], 'cols', [], 'rgb', [], 'mask', []), 1, N);

    for i = visible
        rows = max(1, floor(boxes(i, 1) * hs / H)):min(hs, ceil(boxes(i, 2) * hs / H) + 1);
        cols = max(1, floor(boxes(i, 3) * ws / W)):min(ws, ceil(boxes(i, 4) * ws / W) + 1);
        I = images{i};
        if useGPU, I = gpuArray(I); end

        if s < 0.75 % reduce the image first to avoid aliasing
            I = imresize(im2single(I), max(2, round(size(I, 1:2) * s)), 'bilinear');
        end

        [rgb, weight] = warpToCanvas(I, canvas, i, x(cols), y(rows), 'UseGPU', useGPU, 'Extend', true);
        layers(i) = struct('rows', rows, 'cols', cols, ... % the seams are found on the CPU
            'rgb', gather(rgb) .* reshape(gains(i, :), 1, 1, 3), 'mask', gather(weight) > 0);
    end

    % ---- Brightness of the image blocks ----
    maps = []; xBlock = []; yBlock = [];

    if opts.blockGains
        blockSize = 32; % pixels at the seam scale
        maps = blockGainMaps(layers, visible, [hs ws], blockSize, opts.sigmaN, opts.sigmag);
        xBlock = ((1:size(maps, 2)) - 0.5) * blockSize * W / ws + 0.5;
        yBlock = ((1:size(maps, 1)) - 0.5) * blockSize * H / hs + 0.5;

        for i = visible
            layers(i).rgb = layers(i).rgb .* sampleClamped(maps(:, :, i), xBlock, yBlock, ...
                x(layers(i).cols), y(layers(i).rows), single(0));
        end

    end

    labels = cutSeams(layers, visible, [hs ws]);
    seams = struct('labels', uint16(labels), 'x', x, 'y', y, 'maps', maps, 'xBlock', xBlock, 'yBlock', yBlock);
end

function maps = blockGainMaps(layers, visible, canvasSize, blockSize, sigmaN, sigmag)
    % BLOCKGAINMAPS Solve one brightness gain per image block.
    %   maps = blockGainMaps(layers, visible, canvasSize, blockSize, sigmaN, sigmag)
    %   extends the gain compensation of Brown and Lowe to blocks, which also
    %   reduces vignetting. All gains are solved together and smoothed.
    %
    % Inputs:
    %   layers     - struct array of warped images (rows, cols, rgb, mask)
    %   visible    - indices of the images on the canvas
    %   canvasSize - [height width] of the reduced canvas
    %   blockSize  - block side in pixels of the reduced canvas
    %   sigmaN     - standard deviation of the intensity error (grey levels)
    %   sigmag     - standard deviation of the gains
    %
    % Outputs:
    %   maps - blocksY-by-blocksX-by-N single gains

    arguments
        layers (1, :) struct
        visible (1, :) double
        canvasSize (1, 2) double
        blockSize (1, 1) double {mustBePositive}
        sigmaN (1, 1) double {mustBePositive}
        sigmag (1, 1) double {mustBePositive}
    end

    N = numel(layers);
    nby = ceil(canvasSize(1) / blockSize); nbx = ceil(canvasSize(2) / blockSize);
    nb = nby * nbx;
    [x, y] = meshgrid(1:canvasSize(2), 1:canvasSize(1));
    block = ceil(y / blockSize) + (ceil(x / blockSize) - 1) * nby;
    rowsA = []; colsA = []; valsA = []; b = zeros(nb * N, 1);

    for i = visible

        for j = visible(visible > i)
            [both, ri, ci, rj, cj, rows, cols] = commonArea(layers(i), layers(j));
            if ~any(both, 'all'), continue; end
            id = block(rows, cols); id = id(both);
            Yi = 255 * mean(layers(i).rgb(ri, ci, :), 3);
            Yj = 255 * mean(layers(j).rgb(rj, cj, :), 3);
            n = accumarray(id, 1, [nb 1]);
            mi = accumarray(id, double(Yi(both)), [nb 1]) ./ max(n, 1);
            mj = accumarray(id, double(Yj(both)), [nb 1]) ./ max(n, 1);
            k = find(n); n = n(k); mi = mi(k); mj = mj(k);
            p = k + (i - 1) * nb; q = k + (j - 1) * nb;
            data = n / sigmaN ^ 2; prior = n / sigmag ^ 2;
            rowsA = [rowsA; p; q; p; q]; %#ok<AGROW>
            colsA = [colsA; p; q; q; p]; %#ok<AGROW>
            valsA = [valsA; data .* mi .^ 2 + prior; data .* mj .^ 2 + prior; ...
                         -data .* mi .* mj; -data .* mi .* mj]; %#ok<AGROW>
            b(p) = b(p) + prior; b(q) = b(q) + prior;
        end

    end

    g = ones(nb * N, 1);
    used = b > 0;

    if any(used)
        A = sparse(rowsA, colsA, valsA, nb * N, nb * N);
        g(used) = A(used, used) \ b(used);
    end

    % Smooth twice as OpenCV does, using only the blocks that the image covers
    maps = ones(nby, nbx, N, 'single');
    kernel = [1 2 1]' * [1 2 1] / 16;

    for i = visible
        id = block(layers(i).rows, layers(i).cols);
        has = reshape(double(accumarray(id(layers(i).mask), 1, [nb 1]) > 0), nby, nbx);
        G = reshape(g((1:nb) + (i - 1) * nb), nby, nbx) .* has;

        for t = 1:2
            G = conv2(G, kernel, 'same'); has = conv2(has, kernel, 'same');
        end

        known = has > 1e-6;
        map = ones(nby, nbx);
        map(known) = G(known) ./ has(known);
        maps(:, :, i) = map;
    end

end

function labels = cutSeams(layers, visible, canvasSize)
    % CUTSEAMS Choose one image per pixel with seams where the images agree.
    %   labels = cutSeams(layers, visible, canvasSize) adds the images from left
    %   to right. In the overlap with the images already placed, a minimum cut
    %   finds the border with the smallest color difference.
    %
    % Inputs:
    %   layers     - struct array of warped images (rows, cols, rgb, mask)
    %   visible    - indices of the images on the canvas
    %   canvasSize - [height width] of the reduced canvas
    %
    % Outputs:
    %   labels - canvasSize matrix of image indices, 0 where there is no image

    arguments
        layers (1, :) struct
        visible (1, :) double
        canvasSize (1, 2) double
    end

    labels = zeros(canvasSize);
    placed = zeros([canvasSize 3], 'single'); % colors of the images placed so far
    center = zeros(1, numel(visible));

    for k = 1:numel(visible)
        [~, x] = find(layers(visible(k)).mask);
        center(k) = median([x(:); 0]) + layers(visible(k)).cols(1);
    end

    [~, order] = sort(center);

    for i = visible(order)
        rows = layers(i).rows; cols = layers(i).cols; mask = layers(i).mask;
        lab = labels(rows, cols); old = placed(rows, cols, :);
        overlap = mask & lab > 0;
        onlyNew = mask & lab == 0;
        onlyOld = lab > 0 & ~mask;
        take = onlyNew;

        % Overlap pixels next to an area that only one side covers stay with it
        fromNew = imdilate(onlyNew, ones(3)) & overlap;
        fromOld = imdilate(onlyOld, ones(3)) & overlap & ~fromNew;

        if any(fromNew, 'all') && any(fromOld, 'all')
            cost = double(255 * sqrt(sum((layers(i).rgb - old) .^ 2, 3)));
            take = take | bandedCut(cost, overlap, fromNew, fromOld);
        elseif any(fromNew, 'all')
            take = mask; % the new image covers everything placed here
        end

        lab(take) = i;
        labels(rows, cols) = lab;
        placed(rows, cols, :) = layers(i).rgb .* take + old .* ~take;
    end

end

function newSide = bandedCut(cost, area, fromNew, fromOld)
    % BANDEDCUT Minimum cut that is refined only near a coarse solution.
    %   newSide = bandedCut(cost, area, fromNew, fromOld) first cuts a copy
    %   reduced 3 times, then cuts at full size in a band around that seam.
    %   About 8 times faster than a cut of the whole area; the seams cost
    %   1-3% more.
    %
    % Inputs, outputs:
    %   see minimumCut

    arguments
        cost (:, :) double
        area (:, :) logical
        fromNew (:, :) logical
        fromOld (:, :) logical
    end

    reduction = 3;
    reach = 3 * reduction; % half width of the band
    fine = area;

    if nnz(area) > 5000
        blocks = ceil(size(area) / reduction);
        [row, col] = ndgrid(ceil((1:size(area, 1)) / reduction), ceil((1:size(area, 2)) / reduction));
        block = row + (col - 1) * blocks(1);
        total = @(values) reshape(accumarray(block(:), double(values(:)), [prod(blocks), 1]), blocks);
        count = total(area);
        blockNew = total(fromNew) > 0; blockOld = total(fromOld) > 0;
        both = blockNew & blockOld;
        blockNew = blockNew & ~both; blockOld = blockOld & ~both;

        if any(blockNew, 'all') && any(blockOld, 'all')
            blockSide = minimumCut(total(cost .* area) ./ max(count, 1), count > 0, blockNew, blockOld);
            side = blockSide(block) & area;
            % Pixels near the coarse seam stay open, the others keep their side
            open = imdilate(side, ones(2 * reach + 1)) & imdilate(area & ~side, ones(2 * reach + 1)) & area;
            fine = open | (imdilate(open, ones(3)) & area);
            fromNew = (fromNew & fine) | (fine & ~open & side);
            fromOld = ((fromOld & fine) | (fine & ~open & ~side)) & ~fromNew;
            newSide = side & ~fine;
            if ~any(fromNew, 'all') || ~any(fromOld, 'all'), newSide = side; return; end
            newSide = newSide | minimumCut(cost, fine, fromNew, fromOld);
            return
        end

    end

    newSide = minimumCut(cost, fine, fromNew, fromOld);
end

function newSide = minimumCut(cost, area, fromNew, fromOld)
    % MINIMUMCUT Split an area where the two images differ least.
    %   newSide = minimumCut(cost, area, fromNew, fromOld)
    %
    % Inputs:
    %   cost    - color difference of the images at each pixel
    %   area    - logical, pixels to split
    %   fromNew - logical, pixels of the area that must stay with the new image
    %   fromOld - logical, pixels of the area that must stay with the old images
    %
    % Outputs:
    %   newSide - logical, pixels of the area that go to the new image

    arguments
        cost (:, :) double
        area (:, :) logical
        fromNew (:, :) logical
        fromOld (:, :) logical
    end

    h = size(area, 1);
    pix = find(area); n = numel(pix);
    node = zeros(size(area)); node(pix) = 1:n;
    down = pix(mod(pix, h) ~= 0); down = down(area(down + 1));
    right = pix(pix <= numel(area) - h); right = right(area(right + h));
    from = [down; right]; to = [down + 1; right + h];
    w = cost(from) + cost(to) + 1; % +1 favors short seams in flat areas
    a = node(fromNew); b = node(fromOld);
    hard = 1e7 * ones(numel(a) + numel(b), 1);
    G = digraph([node(from); node(to); repmat(n + 1, numel(a), 1); b(:)], ...
        [node(to); node(from); a(:); repmat(n + 2, numel(b), 1)], [w; w; hard], n + 2);
    [~, ~, side] = maxflow(G, n + 1, n + 2);
    newSide = false(size(area));
    newSide(pix(side(side <= n))) = true;
end
