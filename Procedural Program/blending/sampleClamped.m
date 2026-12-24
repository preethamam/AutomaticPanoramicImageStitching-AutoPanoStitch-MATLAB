function S = sampleClamped(A, xA, yA, x, y, like)
    %SAMPLECLAMPED Linear interpolation on a grid; repeats the edge values.
    %
    % Syntax
    %   S = sampleClamped(A, xA, yA, x, y, like)
    %
    % Inputs
    %   A      - matrix of samples
    %   xA, yA - positions of the columns and rows of A (evenly spaced, increasing)
    %   x, y   - positions of the output columns and rows
    %   like   - single scalar or gpuArray scalar; S is stored on the same device
    %
    % Outputs
    %   S - numel(y)-by-numel(x) single matrix
    %
    % See also: findSeams, blendTile

    arguments
        A (:, :) {mustBeNumericOrLogical}
        xA (1, :) double
        yA (1, :) double
        x (1, :) double
        y (1, :) double
        like (1, 1) {mustBeNumeric}
    end

    % Columns and rows separately
    [r, fr] = gridPosition(yA, y); [c, fc] = gridPosition(xA, x);
    fr = cast(fr(:), 'like', like); fc = cast(fc, 'like', like);
    A = cast(A, 'like', like);
    A = A(r, :) .* (1 - fr) + A(min(r + 1, end), :) .* fr;
    S = A(:, c) .* (1 - fc) + A(:, min(c + 1, end)) .* fc;
end

function [k, f] = gridPosition(grid, q)
    % GRIDPOSITION Locate positions between the points of an even grid.
    %   [k, f] = gridPosition(grid, q)
    %
    % Inputs:
    %   grid - evenly spaced, increasing positions; a single point is allowed
    %   q    - query positions; values outside the grid move to its ends
    %
    % Outputs:
    %   k - index of the grid point before each query position
    %   f - distance to that point in grid steps, in [0,1]

    arguments
        grid (1, :) double
        q (1, :) double
    end

    k = ones(size(q)); f = zeros(size(q));
    if numel(grid) < 2, return; end

    q = min(max(q, grid(1)), grid(end));
    step = grid(2) - grid(1);
    k = min(max(floor((q - grid(1)) / step) + 1, 1), numel(grid) - 1);
    f = min(max((q - grid(k)) / step, 0), 1);
end
