function panoStore = cropNsavePanorama(input, panoStore, cameras, myImg, datasetName)
    %CROPNSAVEPANORAMA Optionally crop panoramas and write images to disk.
    %
    % Syntax
    %   panoStore = cropNsavePanorama(input, panoStore, cameras, myImg, datasetName)
    %
    % Description
    %   Iterates through the panorama store and, if enabled, crops each panorama
    %   using panoramaCropper. It then writes the base, cropped, and annotated
    %   panoramas (when available and enabled) to disk with filenames that encode
    %   projection type, camera motion, dataset index, panorama index, and
    %   dataset name.
    %
    % Inputs
    %   input        - Struct of control flags and parameters:
    %                  • cropPanorama (logical/0-1): if true, compute cropped panoramas.
    %                  • imageWrite (logical): if true, write images to disk.
    %                  • imageSaveFolder (char/string): output folder, created if missing.
    %                  • canvasColor, blackRange, whiteRange, displayPanoramas: used by
    %                    panoramaCropper.
    %                  • imageFormat (char/string): 'jpg' | 'png' | 'tif'.
    %                  • jpegQuality (0-100): quality of the 'jpg' files.
    %                  • cameraMotion (char/string): used in output filenames; 'auto' is replaced by
    %                    the detected motion.
    %                  • showPanoramaImgsNums (logical): image numbers in the annotated output.
    %                  • showCropBoundingBox (logical): image outlines in the annotated output.
    %                    The annotated panorama is saved if either flag is true.
    %   panoStore    - 1-by-M struct array of panoramas. Each element may contain any of
    %                  the fields in projectionNames. Each such field is a cell array with slots:
    %                  {1} base RGB panorama, {2} annotated RGB (optional), {3} cropped RGB (set here).
    %   cameras      - Cell array; cameras{ii} is the camera struct array of panorama ii.
    %   myImg        - Scalar dataset index used in output filenames.
    %   datasetName  - Cell array of dataset names; datasetName{myImg} is used in filenames.
    %
    % Output
    %   panoStore    - The input panoStore updated in-place to include cropped panoramas
    %                  in cell slot {3} for any available projection fields when
    %                  input.cropPanorama is true.
    %
    % Side effects
    %   - Writes files to input.imageSaveFolder when input.imageWrite is true. The
    %     extension <ext> is input.imageFormat.
    %     Filenames follow the patterns:
    %       '<proj>_<cameraMotion>_<myImg>_<ii>_<datasetName>.<ext>'
    %       '<proj>_cropped_<cameraMotion>_<myImg>_<ii>_<datasetName>.<ext>'
    %       '<proj>_annotated_<cameraMotion>_<myImg>_<ii>_<datasetName>.<ext>'
    %     where <proj> is one of projectionNames and ii is the panorama index within
    %     panoStore. <cameraMotion> comes from usedCameraMotion and can differ between
    %     the panoramas of a set.
    %   - Cropping times are printed in the command window.
    %
    % Notes
    %   - Every projection of every panorama is processed; empty ones are skipped.
    %   - A panorama over 65500 pixels high or wide is saved as PNG instead of JPEG.
    %
    % See also: usedCameraMotion, panoramaCropper, writeJPEG, imwrite

    arguments
        input (1, 1) struct
        panoStore (1, :) struct
        cameras cell
        myImg (1, 1) double {mustBeInteger, mustBePositive}
        datasetName cell
    end

    % Basic runtime validations
    if myImg > numel(datasetName) || myImg < 1
        error('cropNsavePanorama:InvalidDatasetIndex', 'myImg (%d) must index into datasetName (numel=%d).', myImg, numel(datasetName));
    end

    if ~(ischar(datasetName{myImg}) || isstring(datasetName{myImg}))
        error('cropNsavePanorama:InvalidDatasetNameType', 'datasetName{myImg} must be char or string.');
    end

    if isfield(input, 'imageWrite') && input.imageWrite && ~isfield(input, 'cameraMotion')
        error('cropNsavePanorama:MissingCameraMotion', 'input.cameraMotion is required when input.imageWrite is true.');
    end

    % Make directory if it doesn't exist
    if ~exist(input.imageSaveFolder, 'dir') && input.imageWrite
        mkdir(input.imageSaveFolder);
    end

    for ii = 1:numel(panoStore)
        % Panorama cropper
        if input.cropPanorama == 1

            for projection = string(fieldnames(panoStore))'
                % Components can have different projections
                if isempty(panoStore(ii).(projection)), continue, end
                tic;
                panoStore(ii).(projection){3} = panoramaCropper(input, panoStore(ii).(projection){1});
                fprintf('Cropped %s panorama in : %f seconds\n', projection, toc);
            end

        end

        % Image write
        if input.imageWrite
            % Slots of panoStore: {1} panorama, {2} annotated, {3} cropped
            for projection = projectionNames()

                if ~isfield(panoStore, projection) || isempty(panoStore(ii).(projection)), continue, end
                store = panoStore(ii).(projection);
                motion = usedCameraMotion(input.cameraMotion, cameras{ii}(1).isPlanar);
                fileEnd = sprintf('_%s_%d_%d_%s', motion, myImg, ii, char(datasetName{myImg}));
                writePanorama(input, store{1}, [char(projection) fileEnd]);

                if input.cropPanorama
                    writePanorama(input, store{3}, [char(projection) '_cropped' fileEnd]);
                end

                if input.showPanoramaImgsNums || input.showCropBoundingBox
                    writePanorama(input, store{2}, [char(projection) '_annotated' fileEnd]);
                end

            end

        end

    end

end

function writePanorama(input, panorama, fileName)
    % WRITEPANORAMA Save one image in the format input.imageFormat.
    %   writePanorama(input, panorama, fileName)
    %
    % Inputs:
    %   input    - struct with the fields imageSaveFolder, imageFormat
    %              ('jpg' | 'png' | 'tif') and jpegQuality
    %   panorama - image to save
    %   fileName - file name without folder and extension
    %
    % Outputs:
    %   none (writes a file)

    arguments
        input (1, 1) struct
        panorama (:, :, :) {mustBeNumeric}
        fileName (1, :) char
    end

    format = validatestring(input.imageFormat, {'jpg', 'png', 'tif'}, 'cropNsavePanorama', 'input.imageFormat');

    if strcmp(format, 'jpg') && max(size(panorama, 1:2)) > 65500
        warning('cropNsavePanorama:TooLargeForJPEG', ...
            'JPEG files are limited to 65500 pixels per side; saving %s as PNG.', fileName);
        format = 'png';
    end

    file = fullfile(input.imageSaveFolder, [fileName '.' format]);

    switch format
        case 'jpg'
            writeJPEG(panorama, file, input.jpegQuality);
        case 'png'
            imwrite(panorama, file);
        case 'tif'
            imwrite(panorama, file, 'Compression', 'lzw');
    end

end
