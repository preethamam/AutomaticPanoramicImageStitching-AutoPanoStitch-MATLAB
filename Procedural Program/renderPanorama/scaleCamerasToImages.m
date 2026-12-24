function [cameraSets, newSizes] = scaleCamerasToImages(cameraSets, refIdxs, panoIndices, oldSizes, newImages)
    %SCALECAMERASTOIMAGES Adapt cameras to images of another size.
    %
    % Syntax
    %   [cameraSets, newSizes] = scaleCamerasToImages(cameraSets, refIdxs, panoIndices, oldSizes, newImages)
    %
    % Description
    %   Cameras estimated on resized images can render the original images after
    %   their intrinsics are scaled; rotations do not depend on the image size.
    %   Homographies of flat scenes are scaled on both sides, so that the canvas
    %   grows by the scale of the reference image.
    %
    % Inputs
    %   cameraSets  - C-by-1 or 1-by-C cell array; each cell is a camera struct array
    %                 with the fields K, f, cx, cy, isPlanar and, for flat scenes,
    %                 H2refined. Empty cells are skipped.
    %   refIdxs     - C-by-1 reference camera of each component (index into its cameras).
    %   panoIndices - Cell array with the image indices of each component.
    %   oldSizes    - N-by-3 sizes of the images used to estimate the cameras.
    %   newImages   - Cell array of the N images to render.
    %
    % Outputs
    %   cameraSets - Cameras that match newImages.
    %   newSizes   - N-by-3 sizes of newImages.
    %
    % See also: displayPanorama, renderPanorama, resizeImagesToLimits

    arguments
        cameraSets cell
        refIdxs (:, 1) double
        panoIndices cell
        oldSizes (:, 3) double {mustBePositive}
        newImages cell
    end

    newSizes = zeros(numel(newImages), 3);

    for i = 1:numel(newImages)
        newSizes(i, :) = size(newImages{i}, 1:3);
    end

    for c = 1:numel(cameraSets)
        cameras = cameraSets{c};
        if isempty(cameras), continue, end

        % Pixel centers are at whole numbers: x_new = s * (x_old - 0.5) + 0.5
        scaling = cell(1, numel(cameras));

        for k = 1:numel(cameras)
            s = newSizes(panoIndices{c}(k), [2 1]) ./ oldSizes(panoIndices{c}(k), [2 1]);
            scaling{k} = [diag(s), 0.5 * (1 - s(:)); 0 0 1];
        end

        for k = 1:numel(cameras)
            cameras(k).K = scaling{k} * cameras(k).K;
            cameras(k).f = cameras(k).K(1, 1);
            cameras(k).cx = cameras(k).K(1, 3);
            cameras(k).cy = cameras(k).K(2, 3);

            if cameras(k).isPlanar
                cameras(k).H2refined = scaling{refIdxs(c)} * cameras(k).H2refined / scaling{k};
            end

        end

        cameraSets{c} = cameras;
    end

end
