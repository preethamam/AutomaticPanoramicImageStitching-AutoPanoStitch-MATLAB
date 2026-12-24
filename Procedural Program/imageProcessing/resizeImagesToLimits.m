function imageFilesResized = resizeImagesToLimits(imageFiles, heightLimit, widthLimit, mode)
    %RESIZEIMAGESTOLIMITS  Aspect-ratio preserving multi-mode image resizing.
    %
    %   imageFilesResized = resizeImagesToLimits(imageFiles, heightLimit, widthLimit, mode)
    %
    %   - Images that all have the same size within [heightLimit,widthLimit] are
    %     returned unmodified in every mode.
    %
    %   Modes:
    %     'fit'      : Isotropic fit within [Hlim,Wlim]. Images keep their own
    %                  (possibly different) sizes and aspect ratios. They are
    %                  NOT stretched to a common size: an anisotropic,
    %                  per-image stretch makes pixels non-square and breaks the
    %                  rotation + focal camera model (K = [f 0 cx; 0 f cy]),
    %                  which shows up as ghosting / smeared seams. Images
    %                  within the limits are not enlarged.
    %     'pad'      : Fit within, then pad to exactly [Hlim,Wlim].
    %     'fillcrop' : Cover [Hlim,Wlim], then center-crop to exactly [Hlim,Wlim].
    %
    %   Uses parfor internally for speed.
    %
    % Inputs
    %   imageFiles  - nonempty cell array of images (HxW or HxWxC)
    %   heightLimit - maximum image height in pixels, Inf for no limit ('fit' only)
    %   widthLimit  - maximum image width in pixels, Inf for no limit ('fit' only)
    %   mode        - (optional) 'fit' (default) | 'pad' | 'fillcrop'
    %
    % Outputs
    %   imageFilesResized - cell array of resized images, same size as imageFiles

    arguments
        imageFiles cell {mustBeNonempty}
        heightLimit (1, 1) {mustBeNumeric, mustBePositive}
        widthLimit (1, 1) {mustBeNumeric, mustBePositive}
        mode char = 'fit'
    end

    % -------- Resolve mode (empty = default, partial names allowed) --------
    if isempty(mode), mode = 'fit'; end
    mode = validatestring(mode, {'fit', 'pad', 'fillcrop'}, mfilename, 'mode', 4);

    % -------- Early exit: same size and within the limits --------
    initialSizes = cellfun(@size, imageFiles, 'UniformOutput', false);
    tooLarge = cellfun(@(s) (s(1) > heightLimit) || (s(2) > widthLimit), initialSizes);
    
    % No image exceeds the limits
    if ~any(tooLarge)
        % Only exit if all sizes are identical
        sizeMat = cell2mat(cellfun(@(s) s(1:2), initialSizes, 'UniformOutput', false));
        if size(unique(sizeMat, 'rows'), 1) == 1
            imageFilesResized = imageFiles; % all same size, nothing to do
            return;
        end
        % Different sizes within limits: 'fit' returns them unchanged,
        % 'pad' / 'fillcrop' bring them to [heightLimit, widthLimit]
    end

    % -------- Stage 1: fit/pad/fillcrop --------
    n = numel(imageFiles);
    stage1 = cell(size(imageFiles));

    parfor k = 1:n
        J = [];
        I = imageFiles{k};
        if isempty(I), stage1{k} = I; continue; end
        [h, w, ~] = size(I);

        switch mode
            case {'fit', 'pad'}
                s = min(heightLimit / h, widthLimit / w); % isotropic fit
                if ~isfinite(s) || s <= 0, s = 1; end
                if s < 1
                    J = imresize(I, s, 'bicubic');
                else
                    J = I;  % keep original if within limits
                end

                if strcmp(mode, 'pad')
                    J = padToBox(J, heightLimit, widthLimit);
                end

            case 'fillcrop'
                s = max(heightLimit / h, widthLimit / w); % cover then crop
                if ~isfinite(s) || s <= 0, s = 1; end
                Jbig = imresize(I, s, 'bicubic');
                J = centerCrop(Jbig, heightLimit, widthLimit);
        end

        stage1{k} = J;
    end

    % 'pad' / 'fillcrop' are identical in size already. 'fit' keeps the
    % isotropic Stage-1 sizes: the downstream pipeline (per-image imageSizes,
    % cx/cy and warps) supports mixed sizes.
    imageFilesResized = stage1;

end

% -------- Helpers --------
function Jpad = padToBox(J, Ht, Wt)
    % PADTOBOX  Pad image to target box using edge replication.
    %
    %   Jpad = padToBox(J, Ht, Wt)
    %
    % Inputs:
    %   J  - HxW x C image (numeric)
    %   Ht - target height (positive integer)
    %   Wt - target width (positive integer)
    %
    % Outputs:
    %   Jpad - Ht x Wt x C image padded using replicate padding

    arguments
        J (:, :, :) {mustBeNumeric}
        Ht (1, 1) {mustBeNumeric, mustBeFinite, mustBePositive}
        Wt (1, 1) {mustBeNumeric, mustBeFinite, mustBePositive}
    end

    [h, w, c] = size(J);

    if h > Ht || w > Wt
        J = centerCrop(J, min(Ht, h), min(Wt, w));
        [h, w, ~] = size(J);
    end

    padTop = floor((Ht - h) / 2);
    padBottom = Ht - h - padTop;
    padLeft = floor((Wt - w) / 2);
    padRight = Wt - w - padLeft;

    if c == 1
        Jpad = padarray(J, [padTop padLeft], 'replicate', 'pre');
        Jpad = padarray(Jpad, [padBottom padRight], 'replicate', 'post');
    else
        Jpad = padarray(J, [padTop padLeft 0], 'replicate', 'pre');
        Jpad = padarray(Jpad, [padBottom padRight 0], 'replicate', 'post');
    end

end

function Jcrop = centerCrop(J, Ht, Wt)
    % CENTERCROP  Center-crop an image to the requested box size.
    %
    %   Jcrop = centerCrop(J, Ht, Wt)
    %
    % Inputs:
    %     J  - HxW x C image
    %     Ht - desired height (positive integer)
    %     Wt - desired width (positive integer)
    %
    % Outputs:
    %     Jcrop - Ht x Wt x C image, cropped from center

    arguments
        J (:, :, :) {mustBeNumeric}
        Ht (1, 1) {mustBeNumeric, mustBeFinite, mustBePositive}
        Wt (1, 1) {mustBeNumeric, mustBeFinite, mustBePositive}
    end

    [h, w, ~] = size(J);
    Ht = min(Ht, h); Wt = min(Wt, w);
    y0 = floor((h - Ht) / 2) + 1;
    x0 = floor((w - Wt) / 2) + 1;
    Jcrop = J(y0:y0 + Ht - 1, x0:x0 + Wt - 1, :);
end
