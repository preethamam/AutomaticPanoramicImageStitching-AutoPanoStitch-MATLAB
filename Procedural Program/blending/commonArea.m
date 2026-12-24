function [both, ri, ci, rj, cj, rows, cols] = commonArea(a, b)
    %COMMONAREA Find the overlap of two warped images.
    %
    % Syntax
    %   [both, ri, ci, rj, cj, rows, cols] = commonArea(a, b)
    %
    % Inputs
    %   a, b - Structs with the fields rows, cols (positions on a common grid) and
    %          mask (logical, true inside the image).
    %
    % Outputs
    %   both       - Logical, true where both images are visible; [] if their boxes
    %                do not meet.
    %   ri, ci     - Rows and columns of the common box inside a.
    %   rj, cj     - The same rows and columns inside b.
    %   rows, cols - The same rows and columns on the common grid.
    %
    % See also: gainCompensation, findSeams

    arguments
        a (1, 1) struct
        b (1, 1) struct
    end

    both = []; [ri, ci, rj, cj, rows, cols] = deal([]);
    if isempty(a.rows) || isempty(b.rows), return; end

    rows = max(a.rows(1), b.rows(1)):min(a.rows(end), b.rows(end));
    cols = max(a.cols(1), b.cols(1)):min(a.cols(end), b.cols(end));
    if isempty(rows) || isempty(cols), return; end

    ri = rows - a.rows(1) + 1; ci = cols - a.cols(1) + 1;
    rj = rows - b.rows(1) + 1; cj = cols - b.cols(1) + 1;
    both = a.mask(ri, ci) & b.mask(rj, cj);
end
