function [panorama, rgbAnnotation, mode] = renderPanorama(images, imgSize, cameras, mode, refIdx, opts)
    %RENDERPANORAMA Render a panorama in the chosen projection.
    %
    % Syntax
    %   [panorama, rgbAnnotation, mode] = renderPanorama(images, imgSize, cameras, mode, refIdx, opts)
    %
    % Description
    %   Projects the images to a common canvas, evens out their brightness and
    %   blends them. Rotating cameras and flat scans, all projections and all
    %   blending modes use the same steps:
    %     1. panoramaCanvas   - view, bounds and size of the canvas
    %     2. canvasCoverage   - where each image lies
    %     3. gainCompensation - one gain per image and color channel
    %     4. blendPanorama    - blending in tiles, on one or several GPUs
    %
    % Inputs
    %   images  - 1-by-N or N-by-1 cell array of images (uint8, uint16 or single).
    %   imgSize - N-by-3 array of [height, width, channels].
    %   cameras - 1-by-N struct array with the fields R (3x3 world->camera), K (3x3)
    %             and isPlanar, and H2refined for flat scans.
    %   mode    - One of projectionNames, 'perspective' (same as 'planar') or 'auto'.
    %             'equirectangular' is the same as 'spherical'. Flat scans ignore it.
    %   refIdx  - Reference camera; sets the default resolution and view.
    %   opts    - Options struct. Missing fields get the defaults listed in
    %             defaultOptions below.
    %
    % Outputs
    %   panorama      - Rendered panorama, H-by-W-by-3 uint8. [] if the CPU memory is
    %                   too small.
    %   rgbAnnotation - Copy with image numbers (opts.showPanoramaImgsNums) and/or image
    %                   outlines (opts.showCropBoundingBox), [] if both are false.
    %   mode          - Projection used. A planar panorama of 180 deg or more becomes
    %                   'cylindrical' (opts.planarWideAction), and 'auto' becomes the
    %                   projection chosen by panoramaCanvas.
    %
    % See also: displayPanorama, panoramaCanvas, gainCompensation, blendPanorama

    arguments
        images cell
        imgSize (:, 3) {mustBeNumeric, mustBeFinite, mustBePositive}
        cameras struct
        mode {mustBeTextScalar}
        refIdx (1, 1) double {mustBeInteger, mustBePositive}
        opts (1, 1) struct = struct()
    end

    opts = defaultOptions(opts, cameras, refIdx);
    panorama = []; rgbAnnotation = [];

    % ---- Canvas; smaller images if the panorama has to be reduced ----
    tic;
    base = baseProjection(mode);
    [canvas, used] = panoramaCanvas(cameras, imgSize, base, refIdx, opts);
    if ~strcmp(used, base), mode = used; end % 'auto', or too wide for a plane
    coverage = tryGPU(@(useGPU) canvasCoverage(canvas, useGPU), opts.useGPU);
    scale = outputScale(canvas, coverage, opts);

    if scale < 1
        [images, cameras, imgSize] = shrinkInputs(images, cameras, refIdx, scale);
        opts.fPan = opts.fPan * scale;
        canvas = panoramaCanvas(cameras, imgSize, used, refIdx, opts);
        coverage = tryGPU(@(useGPU) canvasCoverage(canvas, useGPU), opts.useGPU);
    end

    fprintf('Panorama canvas of %d x %d pixels : %f seconds\n', canvas.size(2), canvas.size(1), toc);

    % ---- Gains and blending ----
    gains = ones(numel(images), 3, 'single');

    if opts.gainCompensation
        tic;
        gains = tryGPU(@(useGPU) gainCompensation(images, canvas, coverage, opts, useGPU), opts.useGPU);
        fprintf('Gain compensation time : %f seconds\n', toc);
    end

    tic;

    try
        [panorama, covered] = blendPanorama(images, canvas, coverage, gains, opts);
    catch ME
        if ~strcmp(ME.identifier, 'MATLAB:nomem'), rethrow(ME); end
        warning('renderPanorama:Alloc', 'Skipping panorama (allocation failed): %s', ME.message);
        return
    end

    fprintf('Rendering with %s blending time : %f seconds\n', opts.blending, toc);

    % ---- Remove the empty border: the outermost image pixels touch the edges ----
    crop = [1, canvas.size(1), 1, canvas.size(2)];

    if opts.cropBorder && ~isempty(covered)
        crop = covered;
        panorama = panorama(crop(1):crop(2), crop(3):crop(4), :);
    end

    if opts.showPanoramaImgsNums || opts.showCropBoundingBox
        rgbAnnotation = annotatePanorama(panorama, canvas, crop, ...
            opts.showCropBoundingBox, opts.showPanoramaImgsNums);
    end

end

function opts = defaultOptions(opts, cameras, refIdx)
    % DEFAULTOPTIONS Fill in missing options and check the values.
    %   opts = defaultOptions(opts, cameras, refIdx)
    %
    % Inputs:
    %   opts    - options struct, may be empty
    %   cameras - camera struct array
    %   refIdx  - reference camera
    %
    % Outputs:
    %   opts - complete options struct

    arguments
        opts (1, 1) struct
        cameras struct
        refIdx (1, 1) double
    end

    defaults = { ...
        'fPan', cameras(refIdx).K(1, 1); ... % pixels per radian or plane unit
        'panoramaScale', 100; ...            % panorama size in percent of the full size
        'maxPanoramaWidth', Inf; ...         % largest panorama width and height in pixels
        'maxPanoramaHeight', Inf; ...
        'maxMegapixel', 50; ...              % largest canvas of the strongly stretched projections
        'margin', 0.01; ...                  % margin around the images, fraction of the size
        'pixelPad', 24; ...                  % extra border of 'planar' and 'stereographic', pixels
        'cropBorder', true; ...              % remove the empty border
        'canvasColor', 'black'; ...          % 'black' | 'white'
        'planarView', 'center'; ...          % 'center' (middle of the panorama) | 'minCanvas' (image with
        ...                                  % the smallest canvas) | 'reference' (camera refIdx)
        'planarVertStretch', 1.2; ...        % planar height limit relative to the undistorted scene, Inf: none
        'planarWideAction', 'cylindrical'; ... % planar at 180 deg or more: 'cylindrical' | 'warn'
        'autoRef', true; ...                 % stereographic: view of the image with the smallest canvas
        'robustPct', [1 99]; ...             % percentiles of the image points used for the flat bounds
        'uvAbsCap', 8; ...                   % largest coordinate of the flat bounds
        'anglePower', 1; ...                 % exponent of the view-angle weight
        'gainCompensation', true; ...        % one gain per image and color channel
        'sigmaN', 10; ...                    % standard deviation of the intensity error
        'sigmag', 0.1; ...                   % standard deviation of the gains
        'blending', 'multiband'; ...         % 'multiband' | 'linear' | 'none'
        'composeNonePolicy', ''; ...         % 'none' only: 'last' | 'first' | 'maxangle' | 'maxweight'
        ...                                  % default: 'last', and 'maxweight' for flat scans
        'pyrLevels', 3; ...                  % bands of 'multiband' without seams
        'pyrSigma', 1; ...                   % its Gaussian sigma
        'seamFinder', 'none'; ...            % 'multiband' only: 'graphcut' (see findSeams) | 'none'
        'seamBands', 7; ...                  % bands across the graph-cut seams
        'seamBase', 'seam'; ...              % coarsest band of 'graphcut': 'seam' | 'feather'
        'blockGains', true; ...              % 'graphcut' only: one gain per image block
        'useGPU', true; ...                  % false: CPU only
        'maxGPUs', Inf; ...                  % largest number of GPUs for the blending
        'tileSize', []; ...                  % tile side in pixels, []: automatic
        'showPanoramaImgsNums', false; ...   % true: annotated copy with the image numbers
        'showCropBoundingBox', false};       % true: annotated copy with the image outlines

    for k = 1:size(defaults, 1)
        if ~isfield(opts, defaults{k, 1}), opts.(defaults{k, 1}) = defaults{k, 2}; end
    end

    if isempty(opts.composeNonePolicy)
        opts.composeNonePolicy = 'last';
        if cameras(1).isPlanar, opts.composeNonePolicy = 'maxweight'; end
    end

    choices = {'blending', {'multiband', 'linear', 'none'}; 'seamFinder', {'graphcut', 'none'}; ...
        'seamBase', {'seam', 'feather'}; 'canvasColor', {'black', 'white'}; ...
        'composeNonePolicy', {'last', 'first', 'maxangle', 'maxweight'}};

    for k = 1:size(choices, 1)
        opts.(choices{k, 1}) = validatestring(opts.(choices{k, 1}), choices{k, 2}, 'renderPanorama', choices{k, 1});
    end

    validateattributes(opts.panoramaScale, {'numeric'}, {'scalar', 'positive', '<=', 100}, 'renderPanorama', 'panoramaScale');
    validateattributes(opts.maxPanoramaWidth, {'numeric'}, {'scalar', 'positive'}, 'renderPanorama', 'maxPanoramaWidth');
    validateattributes(opts.maxPanoramaHeight, {'numeric'}, {'scalar', 'positive'}, 'renderPanorama', 'maxPanoramaHeight');
    opts.useGPU = opts.useGPU && gpuDeviceCount > 0;
end

function scale = outputScale(canvas, coverage, opts)
    % OUTPUTSCALE Reduction that meets the scale and size options.
    %   scale = outputScale(canvas, coverage, opts)
    %
    % Inputs:
    %   canvas   - full-size canvas struct
    %   coverage - struct from canvasCoverage
    %   opts     - options struct; uses panoramaScale, maxPanoramaWidth,
    %              maxPanoramaHeight, maxMegapixel and cropBorder
    %
    % Outputs:
    %   scale - factor for the images, 1 or less

    arguments
        canvas (1, 1) struct
        coverage (1, 1) struct
        opts (1, 1) struct
    end

    scale = min(1, opts.panoramaScale / 100);
    if canvas.stretched, scale = min(scale, sqrt(opts.maxMegapixel * 1e6 / prod(canvas.size))); end

    sizeLimit = [opts.maxPanoramaHeight, opts.maxPanoramaWidth];
    if all(isinf(sizeLimit)), return; end

    outputSize = canvas.size;
    padding = [2, 2]; % pixels that do not shrink with the panorama; 2 for rounding

    if opts.cropBorder
        % The limits apply to the panorama without its empty border
        boxes = coveredBoxes(coverage, [1 canvas.size(1)], [1 canvas.size(2)]);
        boxes = boxes(boxes(:, 1) > 0, :);

        if ~isempty(boxes)
            outputSize = [max(boxes(:, 2)) - min(boxes(:, 1)), max(boxes(:, 4)) - min(boxes(:, 3))] + 1;
        end

    end

    % edgePad is part of the output where the images reach the canvas edge
    padding = max(padding, (outputSize >= canvas.size - 1) .* (2 * canvas.edgePad + 2));

    if any(outputSize * scale + padding - 2 > sizeLimit)
        scale = min([scale, max(sizeLimit - padding, 1) ./ outputSize]);
    end

end

function [images, cameras, imgSize] = shrinkInputs(images, cameras, refIdx, scale)
    % SHRINKINPUTS Reduce the images and adapt the cameras to them.
    %   [images, cameras, imgSize] = shrinkInputs(images, cameras, refIdx, scale)
    %   makes the panorama smaller by the same scale. Reducing the images first
    %   avoids aliasing and saves time and memory in all later steps.
    %
    % Inputs:
    %   images  - cell array of source images
    %   cameras - camera struct array
    %   refIdx  - reference camera index
    %   scale   - scale factor below 1
    %
    % Outputs:
    %   images  - reduced images
    %   cameras - cameras that match the reduced images
    %   imgSize - N-by-3 sizes of the reduced images

    arguments
        images cell
        cameras struct
        refIdx (1, 1) double {mustBeInteger, mustBePositive}
        scale (1, 1) double {mustBePositive}
    end

    oldSizes = zeros(numel(images), 3);

    for i = 1:numel(images)
        oldSizes(i, :) = size(images{i}, 1:3);
        images{i} = imresize(images{i}, max(2, round(oldSizes(i, 1:2) * scale)));
    end

    [cameraSets, imgSize] = scaleCamerasToImages({cameras}, refIdx, {1:numel(images)}, oldSizes, images);
    cameras = cameraSets{1};
end
