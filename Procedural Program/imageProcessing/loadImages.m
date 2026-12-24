function [keypoints, allDescriptors, imagesOriginal, imagesProcessed, imageSizes, ...
              imageNames, numImgs] = loadImages(input, imgSetVector, myImg)
%LOADIMAGES Read an image set, extract features, and return metadata.
%
% Syntax
%   [keypoints, allDescriptors, imagesOriginal, imagesProcessed, imageSizes, ...
%       imageNames, numImgs] = loadImages(input, imgSetVector, myImg)
%
% Description
%   Loads all images from the folder specified by imgSetVector(myImg).folder/name,
%   converts grayscale to 3-channel, reduces images above the size limits, and
%   extracts keypoints and descriptors from the reduced images with the detector
%   specified in input.detector.
%
% Inputs
%   input        - Struct of parameters. Expected fields include:
%                  • heightLimit, widthLimit: largest image size for the alignment, Inf: no limit
%                  • imageAutoOrientation (logical): true applies the EXIF orientation
%                  • detector (char/string): 'HARRIS'|'SIFT'|'vl_SIFT'|'FAST'|'SURF'|'BRISK'|'ORB'|'KAZE'
%                  • Additional detector-specific fields (e.g., SIFT params)
%   imgSetVector - Struct array with fields 'folder' and 'name' defining dataset roots.
%   myImg        - Positive integer index selecting the dataset entry.
%
% Outputs
%   keypoints       - 1-by-N cell; each cell is a K-by-2 array of keypoints [x y].
%   allDescriptors  - 1-by-N cell; descriptors per image, format per detector.
%   imagesOriginal  - N-by-1 cell; RGB images at their original size.
%   imagesProcessed - 1-by-N cell; RGB images reduced to the size limits.
%   imageSizes      - N-by-3 array [height width channels] of imagesProcessed.
%   imageNames      - N-by-1 cell array of image file names (with extensions).
%   numImgs         - Number of images in the dataset folder.
%
% Notes
%   - Each image is resized with one scale factor, so its aspect ratio is kept
%     and the images can differ in size (see resizeImagesToLimits, 'fit').
%
% See also: getFeaturePoints, resizeImagesToLimits, imageDatastore

arguments
    input (1, 1) struct
    imgSetVector (1, :) struct
    myImg (1, 1) double {mustBeInteger, mustBePositive}
end

% Runtime validations
if myImg > numel(imgSetVector)
    error('loadImages:IndexOutOfRange', 'myImg (%d) exceeds imgSetVector length (%d).', myImg, numel(imgSetVector));
end

if ~isfield(imgSetVector, 'folder') || ~isfield(imgSetVector, 'name')
    error('loadImages:InvalidImgSetVector', 'imgSetVector must contain fields ''folder'' and ''name''.');
end

% Read images
imgFolder = fullfile(imgSetVector(myImg).folder, imgSetVector(myImg).name);
imds = imageDatastore(imgFolder);
imds.ReadFcn = @(filename) imreadAutoRotate(filename, input);
imagesOriginal = readall(imds);

% Check if grayscale
imagesOriginal = cellfun(@convertToRGB, imagesOriginal, 'UniformOutput', false);

% Resize images respecting the aspect ratio
imageFiles = resizeImagesToLimits(imagesOriginal, input.heightLimit, input.widthLimit, 'fit');

[~, imageNames, ext] = fileparts(imds.Files);
imageNames = strcat(imageNames, ext);

% Number of images in the folder
numImgs = length(imageFiles);

% Initialize the cell arrays
keypoints = cell(1, numImgs);
allDescriptors = cell(1, numImgs);
imagesProcessed = cell(1, numImgs);

% Feature extraction
parfor i = 1:numImgs

    % Current image
    image = imageFiles{i};

    % Get size of the image
    imageSizes(i, :) = size(image);

    % Store the image
    imagesProcessed{i} = image;

    % Get features and valid points
    [descriptors, points] = getFeaturePoints(input, image);

    % Store the descriptors and points
    keypoints{i} = points;
    allDescriptors{i} = descriptors;
end

end

function out = convertToRGB(img)
    % CONVERTTORGB Convert single-channel image to 3-channel RGB.
    %   out = convertToRGB(img) ensures the output is HxWx3 by replicating a
    %   grayscale input across three channels. If `img` already has three
    %   channels, it is returned unchanged.
    %
    % Inputs
    %   img  - HxWx1 or HxWx3 numeric image array.
    %
    % Outputs
    %   out  - HxWx3 numeric image array.

    arguments
        img (:, :, :) {mustBeNumeric}
    end

    if size(img, 3) == 1
        out = repmat(img, [1, 1, 3]);
    else
        out = img;
    end

end

function img = imreadAutoRotate(filename, input)
    % IMREADAUTOROTATE Read an image file and correct its orientation using EXIF data.
    %
    %   IMG = IMREADAUTOROTATE(FILENAME, INPUT) reads the image at the path FILENAME,
    %   inspects available EXIF orientation metadata (if present), and returns
    %   IMG rotated and/or flipped so that it appears in the standard upright
    %   orientation. The image class (e.g., uint8, uint16) is kept.
    %
    %   Syntax
    %   ------
    %   img = imreadAutoRotate(filename, input)
    %
    %   Inputs
    %   ------
    %   filename  - string or character vector specifying the path to the image
    %               file. Can be an absolute or relative path.
    %   input     - struct with field imageAutoOrientation (logical): true
    %               applies the EXIF orientation, false returns the image
    %               as stored.
    %
    %   Outputs
    %   -------
    %   img       - image array as returned by imread (e.g., MxN for grayscale,
    %               MxNx3 for RGB) with orientation corrected.
    %
    %   Behavior / Notes
    %   ----------------
    %   - The function uses imread to load the image and imfinfo to query the
    %     EXIF metadata. If imfinfo fails or finds no orientation tag, the image
    %     is returned as stored.
    %   - EXIF orientation values and typical corrective actions:
    %       1: no change
    %       2: flip left-right (mirror horizontal)
    %       3: rotate 180 degrees
    %       4: flip up-down (mirror vertical)
    %       5: mirror horizontal, then rotate 90 degrees counterclockwise
    %       6: rotate 90 degrees clockwise
    %       7: mirror horizontal, then rotate 90 degrees clockwise
    %       8: rotate 90 degrees counterclockwise
    %   - Errors of imread, e.g., for a missing file, are not caught.
    %
    %   Examples
    %   --------
    %   img = imreadAutoRotate('photo.jpg', input);      % read and auto-rotate a JPEG
    %   img = imreadAutoRotate('C:\img\scan.tif', input);% read a TIFF and correct orient
    %
    %   See also
    %   --------
    %   imread, imfinfo, rot90, flip

    arguments
        filename {mustBeTextScalar}
        input (1, 1) struct
    end

    % Image reading with EXIF orientation handling
    img = imread(filename);
    
    if input.imageAutoOrientation   
        try
            % Suppress all warnings during EXIF parsing
            warnState = warning('off', 'all');
            cleanupObj = onCleanup(@() warning(warnState));

            info = imfinfo(filename);

            if isfield(info, 'Orientation')

                switch info.Orientation
                    case 1
                        % Normal - no rotation needed
                    case 2
                        img = flip(img, 2); % Horizontal flip
                    case 3
                        img = rot90(img, 2); % 180°
                    case 4
                        img = flip(img, 1); % Vertical flip
                    case 5
                        img = rot90(flip(img, 2), 1); % Transpose
                    case 6
                        img = rot90(img, -1); % 90° CW (common for portrait)
                    case 7
                        img = rot90(flip(img, 2), -1); % Transverse
                    case 8
                        img = rot90(img, 1); % 90° CCW
                end

            end

        catch
            % No EXIF or couldn't read - keep as-is
        end
    else
        % If auto-orientation is disabled, do nothing
    end

end
