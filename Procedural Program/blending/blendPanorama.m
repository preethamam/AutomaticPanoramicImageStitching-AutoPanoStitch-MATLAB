function [panorama, limits] = blendPanorama(images, canvas, coverage, gains, opts)
    %BLENDPANORAMA Blend the images into one panorama, tile by tile.
    %
    % Syntax
    %   [panorama, limits] = blendPanorama(images, canvas, coverage, gains, opts)
    %
    % Description
    %   Splits the canvas into tiles that fit the free memory and shares them
    %   between the available GPUs, or between CPU threads without a GPU. The
    %   tile size and the number of GPUs do not change the result. Tiles that run
    %   out of GPU memory are split and tried again; very small tiles that still
    %   do not fit are blended on the CPU.
    %
    % Inputs
    %   images   - 1-by-N or N-by-1 cell array of source images.
    %   canvas   - Canvas struct from panoramaCanvas.
    %   coverage - Struct from canvasCoverage.
    %   gains    - N-by-3 gains per image and color channel.
    %   opts     - Struct with the fields:
    %                blending   - 'multiband' | 'linear' | 'none'
    %                seamFinder - 'graphcut' | 'none' (multiband only)
    %                seamBands, seamBase, blockGains, sigmaN, sigmag - 'graphcut' only
    %                pyrLevels, pyrSigma - multiband with seamFinder = 'none' only
    %                composeNonePolicy - image shown with blending = 'none': 'last' |
    %                             'first' | 'maxangle' | 'maxweight'
    %                canvasColor - 'black' | 'white'
    %                useGPU     - false: use the CPU only
    %                maxGPUs    - largest number of GPUs to use
    %                tileSize   - tile side in pixels, [] - automatic
    %
    % Outputs
    %   panorama - H-by-W-by-3 uint8 panorama.
    %   limits   - [firstRow lastRow firstCol lastCol] of the covered pixels, [] if
    %              no image is visible.
    %
    % See also: renderPanorama, findSeams, blendTile

    arguments
        images cell
        canvas (1, 1) struct
        coverage (1, 1) struct
        gains (:, 3) {mustBeNumeric}
        opts (1, 1) struct
    end

    H = canvas.size(1); W = canvas.size(2);
    background = 255 * uint8(strcmpi(opts.canvasColor, 'white'));
    panorama = repmat(background, H, W, 3);
    limits = [];
    plan = struct('images', {images}, 'canvas', canvas, 'coverage', coverage, 'gains', single(gains), ...
        'seams', [], 'method', lower(opts.blending), 'policy', lower(opts.composeNonePolicy), ...
        'bands', 1, 'sigma', 0, 'featherBase', false, 'background', background, 'useGPU', opts.useGPU);
    mostBands = max(1, floor(log2(min(H, W))));

    if strcmpi(opts.blending, 'multiband')

        if strcmpi(opts.seamFinder, 'graphcut')
            plan.method = 'seams';
            plan.bands = min(opts.seamBands, mostBands);
            plan.featherBase = strcmpi(opts.seamBase, 'feather');
            plan.seams = tryGPU(@(useGPU) findSeams(images, canvas, coverage, gains, opts, useGPU), opts.useGPU);
        else
            plan.method = 'smooth';
            plan.bands = min(opts.pyrLevels, mostBands);
            plan.sigma = opts.pyrSigma;
        end

    end

    % ---- Tiles, shared between the devices (0: CPU thread) ----
    [tiles, work] = planTiles(plan, opts);
    if isempty(tiles), return; end
    devices = chooseDevices(plan, sum(work), size(tiles, 1), opts);
    share = min(numel(devices), 1 + floor((cumsum(work) - work / 2) / sum(work) * numel(devices)));
    jobs = cell(1, numel(devices));

    if numel(devices) > 1
        % Threads of the background pool see the images without copying them
        for d = 2:numel(devices)
            jobs{d} = parfeval(backgroundPool, @blendTiles, 1, plan, tiles(share == d, :), devices(d));
        end

    end

    for d = 1:numel(devices)
        mine = tiles(share == d, :);

        if d == 1
            results = blendTiles(plan, mine, devices(1));
        else

            try
                results = fetchOutputs(jobs{d});
            catch ME
                warning('blendPanorama:Worker', 'A parallel worker failed (%s); its tiles are blended again.', ME.message);
                results = blendTiles(plan, mine, devices(1));
            end

        end

        for t = 1:numel(results)
            panorama(mine(t, 1):mine(t, 2), mine(t, 3):mine(t, 4), :) = results(t).tile;
            results(t).tile = [];
            limits = joinLimits(limits, results(t).limits);
        end

    end

end

function [tiles, work] = planTiles(plan, opts)
    % PLANTILES Split the canvas into tiles and drop the empty ones.
    %   [tiles, work] = planTiles(plan, opts)
    %
    % Inputs:
    %   plan - struct of blendPanorama
    %   opts - options struct; uses tileSize and maxGPUs
    %
    % Outputs:
    %   tiles - T-by-4 [firstRow lastRow firstCol lastCol]
    %   work  - T-by-1 image pixels to warp and blend in each tile

    arguments
        plan (1, 1) struct
        opts (1, 1) struct
    end

    H = plan.canvas.size(1); W = plan.canvas.size(2);
    [margin, unit] = pyramidMargin(plan.bands, plan.sigma);
    if ~ismember(plan.method, {'seams', 'smooth'}), margin = 0; end

    if ~isempty(opts.tileSize)
        side = opts.tileSize;
    elseif plan.useGPU
        g = gpuDevice;
        side = floor(sqrt(0.7 * double(g.AvailableMemory) / bytesPerPixel(plan.method))) - 2 * margin;
        side = min(max(side, 512), 8192);
        if opts.maxGPUs > 1 && gpuDeviceCount > 1 % enough tiles to share
            side = min(side, max(2048, ceil(sqrt(H * W / (4 * min(opts.maxGPUs, gpuDeviceCount))))));
        end
    else
        side = 1024;
    end

    % Similar tile sizes, aligned with the coarsest band
    rows = splitRange(H, side, unit); cols = splitRange(W, side, unit);
    tiles = zeros(0, 4); work = zeros(0, 1);
    pointArea = H * W / (numel(plan.coverage.x) * numel(plan.coverage.y));

    for c = 1:size(cols, 1)

        for r = 1:size(rows, 1)
            boxes = coveredBoxes(plan.coverage, rows(r, :), cols(c, :));
            if ~any(boxes(:, 1)), continue; end
            inside = plan.coverage.mask(plan.coverage.y >= rows(r, 1) & plan.coverage.y <= rows(r, 2), ...
                plan.coverage.x >= cols(c, 1) & plan.coverage.x <= cols(c, 2), :);
            tiles(end + 1, :) = [rows(r, :), cols(c, :)]; %#ok<AGROW>
            work(end + 1, 1) = nnz(inside) * pointArea + diff(rows(r, :)) * diff(cols(c, :)) + 1; %#ok<AGROW>
        end

    end

end

function parts = splitRange(n, side, unit)
    % SPLITRANGE Split 1:n into parts of similar length.
    %   parts = splitRange(n, side, unit)
    %
    % Inputs:
    %   n    - number of pixels
    %   side - largest length of a part
    %   unit - parts start on multiples of this number, if side allows it
    %
    % Outputs:
    %   parts - P-by-2 [first last]

    arguments
        n (1, 1) double {mustBeInteger, mustBePositive}
        side (1, 1) double {mustBePositive}
        unit (1, 1) double {mustBePositive}
    end

    side = min(max(side, 64), n);
    step = min(ceil(n / ceil(n / side) / unit) * unit, max(floor(side / unit) * unit, unit));
    first = (1:step:n)';
    parts = [first, min(first + step - 1, n)];
end

function bytes = bytesPerPixel(method)
    % BYTESPERPIXEL Peak GPU memory of blendTile per pixel, margins included.
    %   bytes = bytesPerPixel(method)
    %
    % Inputs:
    %   method - 'seams' | 'smooth' | 'linear' | 'none'
    %
    % Outputs:
    %   bytes - bytes per tile pixel

    arguments
        method (1, :) char
    end

    bytes = 80;
    if ismember(method, {'seams', 'smooth'}), bytes = 150; end
end

function devices = chooseDevices(plan, work, tileCount, opts)
    % CHOOSEDEVICES GPUs or CPU threads that share the tiles.
    %   devices = chooseDevices(plan, work, tileCount, opts)
    %
    % Inputs:
    %   plan      - struct of blendPanorama
    %   work      - image pixels to blend
    %   tileCount - number of tiles
    %   opts      - options struct; uses maxGPUs
    %
    % Outputs:
    %   devices - GPU indices, the current GPU first; zeros for CPU threads

    arguments
        plan (1, 1) struct
        work (1, 1) double
        tileCount (1, 1) double
        opts (1, 1) struct
    end

    if ~plan.useGPU
        % One thread per tile in progress, limited by the free memory
        threads = backgroundPool().NumWorkers;

        try
            m = memory; % Windows only
            threads = min(threads, floor(0.5 * m.MemAvailableAllArrays / 1e9));
        catch
            threads = min(threads, 4);
        end

        devices = zeros(1, max(1, min(threads, tileCount)));
        return
    end

    current = gpuDevice().Index;
    devices = current;
    minWork = 1.5e8; % image pixels per GPU that outweigh the start of a worker
    count = min([opts.maxGPUs, gpuDeviceCount, tileCount, floor(work / minWork)]);
    if count < 2, return; end

    others = setdiff(1:gpuDeviceCount, current);
    devices = [current, others(1:count - 1)];
end

function results = blendTiles(plan, tiles, device)
    % BLENDTILES Blend some tiles on one GPU or CPU thread.
    %   results = blendTiles(plan, tiles, device)
    %
    % Inputs:
    %   plan   - struct of blendPanorama
    %   tiles  - T-by-4 [firstRow lastRow firstCol lastCol]
    %   device - GPU index | 0: CPU
    %
    % Outputs:
    %   results - T-by-1 struct array with the outputs tile and limits of blendTile

    arguments
        plan (1, 1) struct
        tiles (:, 4) double
        device (1, 1) double
    end

    results = repmat(struct('tile', [], 'limits', []), size(tiles, 1), 1);
    budget = 0; % bytes for images kept on the GPU
    source = plan.images;

    if device > 0
        g = gpuDevice;
        if g.Index ~= device, g = gpuDevice(device); end
        budget = 0.15 * double(g.AvailableMemory);
        if ~isempty(plan.seams), plan.seams.labels = gpuArray(plan.seams.labels); end
    end

    [margin, ~] = pyramidMargin(plan.bands, plan.sigma);

    for t = 1:size(tiles, 1)

        if budget > 0
            % Keep the images on the GPU as long as neighboring tiles need them
            H = plan.canvas.size(1); W = plan.canvas.size(2);
            boxes = coveredBoxes(plan.coverage, [max(1, tiles(t, 1) - 2 * margin), min(H, tiles(t, 2) + 2 * margin)], ...
                [max(1, tiles(t, 3) - 2 * margin), min(W, tiles(t, 4) + 2 * margin)]);
            plan.images = keepOnGPU(plan.images, source, boxes(:, 1) > 0, budget);
        end

        [results(t).tile, results(t).limits] = blendOrSplit(plan, source, tiles(t, 1:2), tiles(t, 3:4));
    end

end

function images = keepOnGPU(images, source, needed, budget)
    % KEEPONGPU Upload the images of a tile and drop the ones not needed.
    %   images = keepOnGPU(images, source, needed, budget)
    %
    % Inputs:
    %   images - cell array of images, some of them gpuArrays
    %   source - the same images in CPU memory
    %   needed - N-by-1 logical, images of the next tile
    %   budget - largest number of bytes to keep on the GPU
    %
    % Outputs:
    %   images - updated cell array; images over the budget stay in CPU memory

    arguments
        images cell
        source cell
        needed (:, 1) logical
        budget (1, 1) double
    end

    onGPU = reshape(cellfun(@isgpuarray, images), [], 1);

    for i = find(onGPU & ~needed)'
        images{i} = source{i};
    end

    used = 0;

    for i = find(needed)'
        used = used + numel(source{i});
        if used > budget, break; end
        if ~isgpuarray(images{i}), images{i} = gpuArray(source{i}); end
    end

end

function [tile, limits] = blendOrSplit(plan, source, rowLimits, colLimits)
    % BLENDORSPLIT Blend a tile; split it when the GPU runs out of memory.
    %   [tile, limits] = blendOrSplit(plan, source, rowLimits, colLimits). Other
    %   programs can take GPU memory at any time, so no estimate is safe.
    %
    % Inputs:
    %   plan                 - struct of blendPanorama
    %   source               - images in CPU memory
    %   rowLimits, colLimits - [first last] row and column of the tile
    %
    % Outputs:
    %   tile, limits - see blendTile

    arguments
        plan (1, 1) struct
        source cell
        rowLimits (1, 2) double
        colLimits (1, 2) double
    end

    try
        [tile, limits] = blendTile(plan, rowLimits, colLimits);
        return
    catch ME

        if ~plan.useGPU || ~isMemoryError(ME)
            rethrow(ME);
        end

    end

    plan.images = source; % frees the images kept on the GPU
    len = [diff(rowLimits), diff(colLimits)] + 1;

    if max(len) <= 512
        warning('blendPanorama:GPUMemory', 'Not enough free GPU memory; blending a tile on the CPU instead.');
        plan.useGPU = false;
        if ~isempty(plan.seams), plan.seams.labels = gather(plan.seams.labels); end
        [tile, limits] = blendTile(plan, rowLimits, colLimits);
        return
    end

    half = ceil(max(len) / 2);

    if len(1) >= len(2)
        [a, la] = blendOrSplit(plan, source, [rowLimits(1), rowLimits(1) + half - 1], colLimits);
        [b, lb] = blendOrSplit(plan, source, [rowLimits(1) + half, rowLimits(2)], colLimits);
        tile = [a; b];
    else
        [a, la] = blendOrSplit(plan, source, rowLimits, [colLimits(1), colLimits(1) + half - 1]);
        [b, lb] = blendOrSplit(plan, source, rowLimits, [colLimits(1) + half, colLimits(2)]);
        tile = [a, b];
    end

    limits = joinLimits(la, lb);
end

function limits = joinLimits(a, b)
    % JOINLIMITS Smallest box around two boxes.
    %   limits = joinLimits(a, b)
    %
    % Inputs:
    %   a, b - [firstRow lastRow firstCol lastCol] or []
    %
    % Outputs:
    %   limits - box of the same form, [] if both are empty

    arguments
        a (:, :) double
        b (:, :) double
    end

    both = [a; b];
    limits = [];
    if isempty(both), return; end
    limits = [min(both(:, 1)), max(both(:, 2)), min(both(:, 3)), max(both(:, 4))];
end
