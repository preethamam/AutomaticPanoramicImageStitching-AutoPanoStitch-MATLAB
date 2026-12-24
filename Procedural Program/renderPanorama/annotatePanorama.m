function annotated = annotatePanorama(panorama, canvas, crop, showOutlines, showNumbers)
    %ANNOTATEPANORAMA Draw the outline and/or the number of every image.
    %
    % Syntax
    %   annotated = annotatePanorama(panorama, canvas, crop, showOutlines, showNumbers)
    %
    % Description
    %   Line width and font size follow the image size. Outlines that cross the cut
    %   of a full turn continue at the other end. Images that the projection does
    %   not show get no number. The colors are random.
    %
    % Inputs
    %   panorama - Rendered panorama, uint8.
    %   canvas   - Canvas struct from panoramaCanvas.
    %   crop     - [firstRow lastRow firstCol lastCol] of panorama on the canvas.
    %   showOutlines - true: draw the image outlines (default true).
    %   showNumbers  - true: draw the image numbers (default true).
    %
    % Outputs
    %   annotated - Annotated copy of panorama; not annotated above 715 megapixels.
    %
    % See also: renderPanorama, insertShape, insertText

    arguments
        panorama (:, :, 3) uint8
        canvas (1, 1) struct
        crop (1, 4) double
        showOutlines (1, 1) logical = true
        showNumbers (1, 1) logical = true
    end

    if numel(panorama) > intmax('int32')
        % insertShape and insertText crash MATLAB on larger arrays
        warning('renderPanorama:TooLargeToAnnotate', ...
            'The panorama is too large to draw the image outlines and numbers (more than 715 megapixels).');
        annotated = panorama;
        return
    end

    N = size(canvas.toImage, 3);
    [H, W, ~] = size(panorama);
    lineCells = {}; owner = []; % image index of each line
    centers = zeros(N, 2);
    onCanvas = false(N, 1); % some projections leave images out

    for i = 1:N
        [x, y, centers(i, :)] = imageOutline(canvas, i);
        x = x - crop(3) + 1; y = y - crop(1) + 1;
        centers(i, :) = centers(i, :) - crop([3 1]) + 1;
        points = wrapTurn([x', y'; centers(i, :)], canvas);
        onCanvas(i) = any(all(points >= 1 & points <= [W, H], 2));
        if ~showOutlines, continue, end

        if canvas.transposed
            % A full turn runs down the canvas: swap x and y, and swap them back
            lines = outlineOnCanvas(y, x, canvas.period, H);
            lines = cellfun(@(p) reshape(flipud(reshape(p, 2, [])), 1, []), lines, 'UniformOutput', false);
        else
            lines = outlineOnCanvas(x, y, canvas.period, W);
        end

        lineCells = [lineCells, lines]; %#ok<AGROW>
        owner = [owner, repmat(i, 1, numel(lines))]; %#ok<AGROW>
    end

    % Flat projections stretch the canvas far beyond the image size, so their
    % annotations follow the canvas size as well
    [lineWidth, fontSize] = annotationSizes(canvas.imageSizes, [H, W], canvas.stretched);
    colors = brightColors(N);
    annotated = panorama;

    if ~isempty(lineCells)
        annotated = insertShape(annotated, 'Line', lineCells, 'Color', colors(owner, :), 'LineWidth', lineWidth);
    end

    % Numbers at the projected image centers, kept on the canvas
    centers = wrapTurn(centers, canvas);
    shown = onCanvas & all(isfinite(centers), 2);
    centers = max(1, min([W, H] - 2 * fontSize, centers));
    labels = arrayfun(@num2str, 1:N, 'UniformOutput', false);

    if showNumbers && any(shown)
        annotated = insertText(annotated, centers(shown, :), labels(shown), ...
            'FontSize', fontSize, 'BoxColor', 'red', 'TextColor', 'white');
    end

end

function points = wrapTurn(points, canvas)
    % WRAPTURN Move points into the first full turn of the canvas.
    %   points = wrapTurn(points, canvas)
    %
    % Inputs:
    %   points - N-by-2 [x y] in canvas pixels
    %   canvas - canvas struct (see panoramaCanvas)
    %
    % Outputs:
    %   points - the same points; unchanged if the canvas has no full turn

    arguments
        points (:, 2) double
        canvas (1, 1) struct
    end

    if isfinite(canvas.period)
        k = 1 + canvas.transposed; % direction of the full turn
        points(:, k) = mod(points(:, k) - 1, canvas.period) + 1;
    end

end

function [x, y, center] = imageOutline(canvas, i)
    % IMAGEOUTLINE Project the border and the center of an image to the canvas.
    %   [x, y, center] = imageOutline(canvas, i)
    %
    % Inputs:
    %   canvas - canvas struct (see panoramaCanvas)
    %   i      - image index
    %
    % Outputs:
    %   x, y   - canvas columns and rows of the closed outline; NaN where the
    %            border is not visible
    %   center - [x y] of the image center

    arguments
        canvas (1, 1) struct
        i (1, 1) double {mustBeInteger, mustBePositive}
    end

    h = canvas.imageSizes(i, 1); w = canvas.imageSizes(i, 2);
    n = max(256, ceil(max(h, w) / 4)); % points per edge
    inset = max(1, ceil(0.5 * max(h, w) / n)); % keeps the line inside the image
    u = linspace(1 + inset, w - inset, n); v = linspace(1 + inset, h - inset, n);
    one = ones(1, n);
    u = [u, (w - inset) * one, flip(u), (1 + inset) * one, (1 + w) / 2];
    v = [(1 + inset) * one, v, (h - inset) * one, flip(v), (1 + h) / 2];
    ray = canvas.toImage(:, :, i) \ [u; v; ones(1, numel(u))];

    [a, b] = raysToSurface(ray, canvas.surface, canvas.limit);
    if canvas.transposed, [a, b] = deal(b, a); end
    x = (a - canvas.origin(1)) * canvas.scale(1) + 1;
    y = (b - canvas.origin(2)) * canvas.scale(2) + 1;
    center = [x(end), y(end)];
    x(end) = []; y(end) = [];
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

function [lineWidth, fontSize] = annotationSizes(imageSizes, canvasSize, stretched)
    % ANNOTATIONSIZES Box line width and label font size for the image resolution.
    %   [lineWidth, fontSize] = annotationSizes(imageSizes, canvasSize, stretched)
    %   A line width of 2 and a font size of 24 suit images with an 800 pixel long
    %   side. Both grow in proportion for larger images, so the annotations look
    %   the same with and without input resizing. They never go below 2 and 24.
    %
    % Inputs:
    %   imageSizes - N-by-3 image sizes
    %   canvasSize - [height width] of the panorama
    %   stretched  - true: use the larger of the image and canvas scales, which
    %                keeps the annotations readable on strongly stretched canvases
    %
    % Outputs:
    %   lineWidth - line width in pixels for insertShape (integer, >= 2)
    %   fontSize  - font size for insertText (integer, 24 to 200)

    arguments
        imageSizes (:, 3) double
        canvasSize (1, 2) double
        stretched (1, 1) logical
    end

    % Median, so that one odd-sized image does not set the scale
    scale = max(1, median(max(imageSizes(:, 1:2), [], 2)) / 800);
    if stretched, scale = max(scale, sqrt(prod(canvasSize)) / 1100); end
    lineWidth = round(2 * scale);
    fontSize = min(200, round(24 * scale)); % 200 is the limit of insertText
end
