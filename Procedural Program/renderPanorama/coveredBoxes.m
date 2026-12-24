function boxes = coveredBoxes(coverage, rowLimits, colLimits)
    %COVEREDBOXES Bounding box of every image inside a part of the canvas.
    %
    % Syntax
    %   boxes = coveredBoxes(coverage, rowLimits, colLimits)
    %
    % Inputs
    %   coverage  - Struct from canvasCoverage.
    %   rowLimits - [first last] canvas row.
    %   colLimits - [first last] canvas column.
    %
    % Outputs
    %   boxes - N-by-4 [firstRow lastRow firstCol lastCol] on the canvas, at most
    %           one grid step too large. Zeros: the image is not visible there.
    %
    % See also: canvasCoverage, blendTile

    arguments
        coverage (1, 1) struct
        rowLimits (1, 2) double
        colLimits (1, 2) double
    end

    x = coverage.x; y = coverage.y; step = coverage.step;
    inCols = find(x >= colLimits(1) - step(1) & x <= colLimits(2) + step(1));
    inRows = find(y >= rowLimits(1) - step(2) & y <= rowLimits(2) + step(2));
    N = size(coverage.mask, 3);
    boxes = zeros(N, 4);
    if isempty(inCols) || isempty(inRows), return; end

    part = coverage.mask(inRows, inCols, :);
    rows = reshape(any(part, 2), numel(inRows), N);
    cols = reshape(any(part, 1), numel(inCols), N);

    for i = find(any(rows, 1))
        r = inRows([find(rows(:, i), 1), find(rows(:, i), 1, 'last')]);
        c = inCols([find(cols(:, i), 1), find(cols(:, i), 1, 'last')]);
        box = [max(y(r(1)) - step(2), rowLimits(1)), min(y(r(2)) + step(2), rowLimits(2)), ...
            max(x(c(1)) - step(1), colLimits(1)), min(x(c(2)) + step(1), colLimits(2))];
        if box(1) <= box(2) && box(3) <= box(4), boxes(i, :) = box; end
    end

end
