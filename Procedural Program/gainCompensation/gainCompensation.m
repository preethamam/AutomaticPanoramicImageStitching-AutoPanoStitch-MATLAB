function gains = gainCompensation(images, canvas, coverage, opts, useGPU)
    %GAINCOMPENSATION Brightness gains that make overlapping images agree.
    %
    % Syntax
    %   gains = gainCompensation(images, canvas, coverage, opts, useGPU)
    %
    % Description
    %   Solves Eq. (29) of Brown and Lowe (2007) for one gain per image and color
    %   channel. The mean colors of the overlaps are measured on a coarse grid of
    %   canvas points, for rotating cameras and flat scans alike.
    %
    % Inputs
    %   images   - 1-by-N or N-by-1 cell array of source images.
    %   canvas   - Canvas struct from panoramaCanvas.
    %   coverage - Struct from canvasCoverage.
    %   opts     - Struct with the fields:
    %                sigmaN - standard deviation of the intensity error (grey levels)
    %                sigmag - standard deviation of the gains
    %   useGPU   - true: compute on the current GPU.
    %
    % Outputs
    %   gains - N-by-3 single gains, limited to [0.25, 4].
    %
    % See also: renderPanorama, findSeams

    arguments
        images cell
        canvas (1, 1) struct
        coverage (1, 1) struct
        opts (1, 1) struct
        useGPU (1, 1) logical
    end

    N = numel(images);
    gains = ones(N, 3, 'single');
    minSamples = 50; % smallest overlap that is used

    % Every 4th canvas pixel, or fewer on very large canvases
    H = canvas.size(1); W = canvas.size(2);
    stride = max(4, ceil(sqrt(H * W / 4e6)));
    x = 1:stride:W; y = 1:stride:H;
    boxes = coveredBoxes(coverage, [1 H], [1 W]);
    visible = find(boxes(:, 1) > 0)';
    layers = repmat(struct('rows', [], 'cols', [], 'rgb', [], 'mask', []), 1, N);

    for i = visible
        rows = find(y >= boxes(i, 1) & y <= boxes(i, 2)); cols = find(x >= boxes(i, 3) & x <= boxes(i, 4));
        if isempty(rows) || isempty(cols), continue; end
        [rgb, weight] = warpToCanvas(images{i}, canvas, i, x(cols), y(rows), 'UseGPU', useGPU);
        layers(i) = struct('rows', rows, 'cols', cols, 'rgb', 255 * rgb, 'mask', weight > 0);
    end

    % ---- Number of common pixels and mean colors per image pair ----
    pairs = zeros(0, 2); sums = {};

    for i = visible

        for j = visible(visible > i)
            [both, ri, ci, rj, cj] = commonArea(layers(i), layers(j));
            if isempty(both), continue; end
            pairs(end + 1, :) = [i, j]; %#ok<AGROW>
            sums{end + 1} = [sum(both, 'all'); ...
                reshape(sum(layers(i).rgb(ri, ci, :) .* both, [1 2]), 3, 1); ...
                reshape(sum(layers(j).rgb(rj, cj, :) .* both, [1 2]), 3, 1)]; %#ok<AGROW>
        end

    end

    if isempty(sums), return; end
    sums = double(gather(cat(2, sums{:}))); % one transfer for all pairs
    used = sums(1, :) >= minSamples;
    pairs = pairs(used, :); sums = sums(:, used);
    if isempty(pairs), return; end

    % ---- One linear system per color channel ----
    count = sums(1, :)';
    p = pairs(:, 1); q = pairs(:, 2);
    data = count / opts.sigmaN ^ 2; prior = count / opts.sigmag ^ 2;
    b = accumarray([p; q], [prior; prior], [N 1]);
    overlaps = b > 0;

    for channel = 1:3
        mi = sums(1 + channel, :)' ./ count; mj = sums(4 + channel, :)' ./ count;
        A = accumarray([p, p; q, q; p, q; q, p], ...
            [data .* mi .^ 2 + prior; data .* mj .^ 2 + prior; -data .* mi .* mj; -data .* mi .* mj], [N N]);
        A = A + 1e-8 * eye(N);
        g = ones(N, 1); % images without an overlap keep 1
        g(overlaps) = A(overlaps, overlaps) \ b(overlaps);
        gains(:, channel) = single(min(max(g, 0.25), 4));
    end

end
