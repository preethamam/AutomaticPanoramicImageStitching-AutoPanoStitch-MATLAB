function coverage = canvasCoverage(canvas, useGPU)
    %CANVASCOVERAGE Find where each image lies on the canvas.
    %
    % Syntax
    %   coverage = canvasCoverage(canvas, useGPU)
    %
    % Description
    %   Tests a coarse grid of at most 512-by-512 canvas points against every
    %   image. The later steps use it to skip images that do not touch a tile.
    %
    % Inputs
    %   canvas - Canvas struct from panoramaCanvas.
    %   useGPU - true: compute on the current GPU.
    %
    % Outputs
    %   coverage - Struct with the fields
    %                x, y - canvas columns and rows of the grid points
    %                mask - numel(y)-by-numel(x)-by-N logical, true inside image i
    %                step - largest distance between grid points, [columns rows]
    %
    % See also: coveredBoxes, panoramaCanvas

    arguments
        canvas (1, 1) struct
        useGPU (1, 1) logical
    end

    x = unique(round(linspace(1, canvas.size(2), min(canvas.size(2), 512))));
    y = unique(round(linspace(1, canvas.size(1), min(canvas.size(1), 512))));
    N = size(canvas.toImage, 3);
    mask = false(numel(y), numel(x), N);

    for i = 1:N
        [~, weight] = warpToCanvas([], canvas, i, x, y, 'UseGPU', useGPU, 'Feather', false);
        mask(:, :, i) = gather(weight > 0);
    end

    coverage = struct('x', x, 'y', y, 'mask', mask, 'step', [max([diff(x), 0]), max([diff(y), 0])]);
end
