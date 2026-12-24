function panoStore = displayPanorama(input, finalPanoramaTforms, ...
        finalrefIdxs, imagesAll, imageSizesAll, panoIndices)
    %DISPLAYPANORAMA Render panoramas for selected projections and optionally display them.
    %
    % Syntax
    %   panoStore = displayPanorama(input, finalPanoramaTforms, finalrefIdxs, imagesAll, imageSizesAll, panoIndices)
    %
    % Description
    %   For each panorama component, this function renders panoramas in one or more
    %   projection models specified by input.panoramaProjection using renderPanorama.
    %   The rendered RGB panorama and an optional annotated RGB image are stored in
    %   the returned panoStore struct. When input.displayPanoramas is true, the
    %   panoramas are displayed in figures. The function also constructs an options
    %   struct for rendering and blending from fields in input.
    %
    % Inputs
    %   input               - Struct of parameters and display options. Expected fields include:
    %                         • panoramaProjection: string/cell array of projections to render,
    %                           e.g., ["planar","cylindrical",...], "auto" or "all".
    %                         • cameraMotion: camera motion, printed in the command window.
    %                         • canvasColor, gainCompensation, sigmaN, sigmag, bands,
    %                           blending, seamFinder, seamBands, seamBase, blockGains, panoramaScale,
    %                           maxPanoramaWidth, maxPanoramaHeight, maxGPUs,
    %                           MBBsigma, showPanoramaImgsNums, showCropBoundingBox,
    %                           planarView, planarWideAction, fullPlanarPanorama,
    %                           displayPanoramas (logical).
    %   finalPanoramaTforms - C-by-1 cell array; for each component i, finalPanoramaTforms{i}
    %                         is an array of camera structs with fields including K (intrinsics)
    %                         and the required pose/transform data for rendering. Empty
    %                         cells are skipped.
    %   finalrefIdxs        - C-by-1 numeric array with the reference camera of each component,
    %                         as an index into finalPanoramaTforms{i}.
    %   imagesAll           - N-by-1 cell array of source images.
    %   imageSizesAll       - N-by-3 numeric array of image sizes [height, width, channels].
    %   panoIndices         - C-by-1 cell array; panoIndices{i} lists the absolute image indices
    %                         belonging to component i.
    %
    % Output
    %   panoStore           - 1-by-C struct array. For each component i, fields may include
    %                         any of projectionNames, depending on requested projections. Each field is
    %                         a 1x2 cell array: {1} RGB panorama, {2} annotated RGB (may be empty).
    %
    % Side effects
    %   - Closes all open figures before each component (close all).
    %   - When input.displayPanoramas is true, opens figure windows and displays panoramas.
    %
    % Notes
    %   - The resolution is cameras(refIdx).K(1,1) pixels per radian or plane unit.
    %   - If the memory is too small for a panorama, the function stops there and returns
    %     the panoramas rendered so far.
    %
    % See also: renderPanorama, cropNsavePanorama, imshow, figure

    arguments
        input (1, 1) struct
        finalPanoramaTforms cell
        finalrefIdxs (:, 1) double {mustBeInteger, mustBeInteger}
        imagesAll cell
        imageSizesAll (:, 3) double {mustBeNumeric, mustBeFinite, mustBePositive}
        panoIndices cell
    end

    % Basic runtime validations
    C = numel(finalPanoramaTforms);

    if numel(finalrefIdxs) ~= C
        error('displayPanorama:InvalidRefIdxsLength', 'finalrefIdxs must have one entry per component (%d).', C);
    end

    if numel(panoIndices) ~= C
        error('displayPanorama:InvalidPanoIndicesLength', 'panoIndices must have one cell per component (%d).', C);
    end

    Nimgs = numel(imagesAll);

    for iiChk = 1:C
        idxs = panoIndices{iiChk};

        if ~isnumeric(idxs) || ~isvector(idxs)
            if isempty(idxs), continue, end
            error('displayPanorama:InvalidPanoIndexType', 'panoIndices{%d} must be a numeric vector of image indices.', iiChk);
        end

        if ~isempty(idxs) && (min(idxs) < 1 || max(idxs) > Nimgs)
            error('displayPanorama:ImageIndexOutOfBounds', 'panoIndices{%d} has indices outside 1..%d.', iiChk, Nimgs);
        end

    end

    % Initialize
    panoStore = struct();

    for ii = 1:length(finalPanoramaTforms)

        if isempty(finalPanoramaTforms{ii}), continue, end

        % Close all figures
        close all;
        cameras = finalPanoramaTforms{ii};
        refIdx = finalrefIdxs(ii);
        images = imagesAll(panoIndices{ii});
        imageSizes = imageSizesAll(panoIndices{ii}, :);

        % Rendering options
        opts = struct('fPan', cameras(refIdx).K(1, 1), 'anglePower', 2, 'cropBorder', true, ...
            'canvasColor', input.canvasColor, ...
            'gainCompensation', input.gainCompensation, ...
            'sigmaN', input.sigmaN, ...
            'sigmag', input.sigmag, ...
            'pyrLevels', input.bands, ...
            'blending', input.blending, ...
            'seamFinder', input.seamFinder, ...
            'seamBands', input.seamBands, ...
            'seamBase', input.seamBase, ...
            'blockGains', input.blockGains, ...
            'panoramaScale', input.panoramaScale, ...
            'maxPanoramaWidth', input.maxPanoramaWidth, ...
            'maxPanoramaHeight', input.maxPanoramaHeight, ...
            'pyrSigma', input.MBBsigma, ...
            'maxGPUs', input.maxGPUs, ...
            'showPanoramaImgsNums', input.showPanoramaImgsNums, ...
            'showCropBoundingBox', input.showCropBoundingBox, ...
            'planarView', input.planarView, ...
            'planarWideAction', input.planarWideAction);

        % Planar canvas height: keep the full panorama or use the default crop
        if input.fullPlanarPanorama
            opts.planarVertStretch = Inf;
        end

        % Render all projections panorama
        names = projectionNames();
        projections = requestedProjections(input.panoramaProjection, cameras(1).isPlanar);
        motion = usedCameraMotion(input.cameraMotion, cameras(1).isPlanar);
        if strcmpi(input.cameraMotion, 'auto'), motion = sprintf('auto (%s)', motion); end

        drawn = struct(); % projection -> name that its picture is stored under

        for jj = 1:numel(projections)
            projection = projections(jj);
            fprintf('\nPanorama %d | Camera motion: %s | Projection %d of %d: %s\n', ...
                ii, motion, jj, numel(projections), projection);

            % Second names, such as 'equirectangular' for 'spherical', give the same
            % picture. A planar panorama of 180 deg or more was drawn as cylindrical
            base = baseProjection(projection);

            if isfield(drawn, base)
                source = drawn.(base);
                fprintf('Same picture as %s\n', source);

                if strcmp(baseProjection(source), base)
                    panoStore(ii).(projection) = panoStore(ii).(source);
                end

                continue
            end

            % The projection can change: "auto" is replaced by the chosen one, and
            % planar becomes cylindrical at 180 deg or more
            [panorama, annoRGB, projection] = renderPanorama(images, imageSizes, cameras, projection, refIdx, opts);

            if isempty(panorama)
                warning('displayPanorama:Skipped', ...
                    'Panorama skipped due to insufficient memory for %s frame.', projection);
                % Skips the remaining projections and components as well
                return
            end

            % Store panoramas
            if ismember(projection, names)
                panoStore(ii).(projection) = {panorama, annoRGB};
                drawn.(base) = projection;
                drawn.(baseProjection(projection)) = projection;
            end

        end

        fprintf('\n');

        if input.displayPanoramas
            for name = names

                if isfield(panoStore, name) && ~isempty(panoStore(ii).(name))
                    title = char(name);
                    figure('Name', [upper(title(1)), title(2:end), ' panorama']);
                    imshow(panoStore(ii).(name){1})
                end

            end

            % Pause to show the panorama
            pause(1)
        end

    end

end

function projections = requestedProjections(value, isFlat)
    % REQUESTEDPROJECTIONS Projections to render for input.panoramaProjection.
    %   projections = requestedProjections(value, isFlat)
    %
    % Inputs:
    %   value  - names from projectionNames, "auto" or "all"; string array,
    %            character vector or cell array
    %   isFlat - true: flat scan, which looks the same in every projection
    %
    % Outputs:
    %   projections - 1-by-P string array; "all" gives every projection, or only
    %                 "planar" for a flat scan

    arguments
        value {mustBeText}
        isFlat (1, 1) logical
    end

    names = projectionNames();
    projections = reshape(string(value), 1, []);

    for k = 1:numel(projections)
        projections(k) = validatestring(projections(k), [names, "auto", "all"], ...
            'displayPanorama', 'input.panoramaProjection');
    end

    if any(projections == "all")
        projections = names;
        if isFlat, projections = "planar"; end
    end

end
