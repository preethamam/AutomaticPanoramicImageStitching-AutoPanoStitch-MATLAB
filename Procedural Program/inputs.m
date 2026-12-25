%% Inputs
%--------------------------------------------------------------------------
% I/O

% Folder path
if ismac
    % Code to run on Mac platform
    folderPath = '../../../../../../../Team Work/Team CrackSTITCH/Datasets/Generic';
elseif isunix
    % Code to run on Linux platform
    folderPath = '../../../../../../../Team Work/Team CrackSTITCH/Datasets/Generic';
elseif ispc
    % Code to run on Windows platform
    folderPath = '..\..\..\..\..\..\Team Work\Team CrackSTITCH\Datasets\Generic';
else
    disp('Platform not supported')
end

% Folder name that consists of the images set
folderName = '';
input.imageSaveFolder = '..\..\..\..\..\..\Team Work\Team CrackSTITCH\Results\AutoPanoStitch\Spherical 1 - MyTforms Maxmatches 300 MaxIter 100 Fglobal';

%% Inputs 2
%--------------------------------------------------------------------------
% Parallel workers
input.numCores = str2double(getenv('NUMBER_OF_PROCESSORS')); % Number of cores for parallel processing
input.poolType = 'numcores';                                 % 'numcores' | 'Threads'

%% Inputs 3
% Pre-processing
input.imageAutoOrientation = true;                      % Detect and fix image orientation based on EXIF data 
                                                        % false - off | true - on

% Feature extraction (SIFT recommended as you get large number of consistent features)
input.detector = 'SIFT';                                % 'SIFT' | 'vl_SIFT' | 'HARRIS' | 'FAST' | 'SURF' | 'BRISK' | 'ORB' | 'KAZE'
                                                        % Non-binary: 'SIFT' | 'vl_SIFT' | 'SURF' | 'KAZE'
                                                        % Binary: 'HARRIS' | 'FAST' | 'BRISK' | 'ORB'
input.Sigma = 1.6;                                      % Sigma of the Gaussian (1.4142135623)
input.NumLayersInOctave = 4;                            % Number of layers in each octave -- SIFT only
input.ContrastThreshold = 0.00133;                      % Contrast threshold for selecting the strongest features,
                                                        % specified as a non-negative scalar in the range [0,1].
                                                        % The threshold is used to filter out weak features in
                                                        % low-contrast regions of the image. -- SIFT only
input.EdgeThreshold = 6;                                % Edge threshold, specified as a non-negative scalar greater than or equal to 1.
                                                        % The threshold is used to filter out unstable edge-like features  -- SIFT only

% Features matching
input.k = 10;                                           % Brown-Lowe uses k=4 (use many for some similar looking grayscale images)
input.BFMatch = 0;                                      % Brute-force matcher for the binary features in global feature matching
input.matchFeaturesPairwise = 1;                        % Match features by pairwise images (1 - true) or globally (0 - false)
input.useMATLABFeatureMatch = 1;                        % Use MATLAB default pairwise matchFeatures function: 0-off | 1-on (very fast)
input.Matchingmethod = 'Approximate';                   % 'Exhaustive' (default) | 'Approximate'
input.ApproxFloatNNMethod = 'subsetpdist2';             % Nearset neighbor finding methods: 'pca2nn' 'subsetpdist2'; 'kdtree'
                                                        % Speed: fast | slow | super slow
                                                        % Accuracy: ordinary | very accurate | very accurate
input.Matchingthreshold = 1.5;                          % 10.0 or 1.0 (default) | percent value in the range (0, 100] | depends on

                                                        % binary and non-binary features. 
                                                        % Default: 3.5. Increase this to >= 10 for binary features
input.Ratiothreshold = 0.6;                             % ratio in the range (0,1]

% Image matching                                        (RANSAC/MLESAC) MLESAC - recommended
input.useMATLABImageMatching = 0;                       % Use MATLAB default estgeotform2d function: 0-off | 1-on
input.imageMatchingMethod = 'ransac';                   % 'ransac' | 'mlesac'. RANSAC or MLESAC. Both gives consistent matches.
                                                        % MLESAC - recommended. As it has some tight bounds and validation checks.
input.mBrownLowe = 6;                                   % Potential image matches (Brown-Lowe use m = 6)

% RANSAC execution time for projective case is ~1.35 times higher than MLESAC.
input.maxIter = 1000;                                   % RANSAC/MLESAC maximum iterations
input.maxDistance = 3.5;                                % Maximum distance (pixels) increase this to get more matches. Default: 1.5
                                                        % For large image RANSAC/MLESAC requires maxDistance 1-3+ pixels
                                                        % more than the default value of 3.5 pixels.
input.inliersConfidence = 99.9;                         % Inlier confidence [0, 100]
input.showAdjacencyGraph = false;                       % Display image matching graph

% Bundle adjustment (BA)
input.maxIterLM = 100;                                  % Maximum Levenberg-Marquardt iterations
input.lambda = 1e-3;                                    % Initial damping factor for LM
input.sigmaHuber = 2.0;                                 % Huber loss function standard deviation
input.verboseLM = false;                                % true - display LM iterations | false - silent
input.verboseInitRKf = false;                           % true - display initialize R, K an f module outputs | false - silent
input.focalEstimateMethod = 'shumSzeliskiOneHPaper';    % 'wConstraint' (higher sometimes)
                                                        % 'shumSzeliskiOneHPaper' (stable)
input.residualOneDirection = false;                     % false - two-directional residuals | true - one-directional residuals
input.MaxMatches = 500;                                 % Maximum matches to consider
                                                        % 300 to 500 (500 sweet spot) | Inf for all

% Panorama straightening
input.straightenPanoramas = true;                       % true = auto mode | false = off
input.straighteningUpangleT = [60, 60, 105];            % Up angle thresholds
input.straighteningThetaT = 90;                         % Rotation angle threshold

% Camera motion and projection
input.cameraMotion = 'auto';                            % How the camera moved between the images:
                                                        % 'auto'              - rotating, or the best of the four flat motions if a flat scan is detected
                                                        % 'rotating'          - camera turns on the spot (3 angles and focal length)
                                                        %                       (perspective: use with panoramaProjection = "planar")
                                                        % 'planar'            - also Similarity. Flat scene: shift, rotation and scale (collage)
                                                        % 'planarSkew'        - also Affine. As 'planar', with skew and unequal scale
                                                        % 'planarPerspective' - also Projective, Homography. As 'planarSkew', with perspective (camera tilts)
                                                        % 'translation'       - also Shift only. Flat scene: images are moved, not changed (reposition)
                                                        % The four flat motions ignore the projection and straightening
input.panoramaProjection = "auto";                      % How the panorama of a rotating camera is drawn:
                                                        % "auto"                  - chosen from the angles that the images cover: planar up to
                                                        %                           45 deg from the center in each direction, cylindrical if wider,
                                                        %                           spherical if also over 45 deg above or below the horizon
                                                        % "all"                   - every projection below, one file each; a flat scan is saved once
                                                        % "planar"                - also Perspective, Rectilinear. Straight lines stay straight; below 180 deg
                                                        % "cylindrical"           - wide panoramas, up to 360 deg
                                                        % "spherical"             - also Equirectangular. Wide and tall panoramas, up to 360 x 180 deg
                                                        % "equirectangular"       - same picture as "spherical"
                                                        % "stereographic"         - round, seen from an input image; below 360 deg
                                                        % "mercator"              - wide and tall panoramas, up to 85 deg above and below the horizon
                                                        % "vedutismo"             - also Panini. Streets and interiors, up to 240 deg; vertical lines stay straight
                                                        % "fisheye"               - also Full frame fisheye. Round, up to 360 deg
                                                        % "orthographic"          - globe, up to 180 deg
                                                        % "transverseCylindrical" - tall panoramas, up to 160 deg wide
                                                        % "transverseSpherical"   - also Transverse equirectangular. Tall panoramas, up to 180 deg wide
                                                        % "transverseMercator"    - tall panoramas, up to 170 deg wide
                                                        % "transverseVedutismo"   - also Transverse Panini. Towers; horizontal lines stay straight
                                                        % "circularFisheye"       - also Circular fisheye. Same picture as "fisheye"
                                                        % "stereographicDown"     - also Stereographic down. Looking straight down
                                                        % "littlePlanet"          - also Little Planet, 300 deg Stereographic. Same picture as "stereographicDown"
                                                        % "cubeFace"              - also Cube face, 90 deg Rectilinear. Same picture as "planar"
                                                        % "fullSphere"            - also 360 x 180 deg Equirectangular. Same picture as "spherical"
                                                        % Several at once: ["planar", "cylindrical", "spherical"]

% Gain compensation
input.gainCompensation = 1;                             % 1 - on | 0 - off
input.sigmaN = 10;                                      % Standard deviations of the normalised intensity error
input.sigmag = 0.1;                                     % Standard deviations of the gain

% Blending
input.blending = 'multiband';                           % 'multiband' | 'linear' | 'none'
input.bands = 3;                                        % bands (2 - 6 is enough); seamFinder = 'none' only
input.MBBsigma = 1;                                     % Multi-band Gaussian sigma; seamFinder = 'none' only
input.seamFinder = 'graphcut';                          % Multiband only: how overlapping images are combined
                                                        % 'graphcut' - one image per pixel, seams where images agree (no ghosting)
                                                        % 'none'     - weighted average of all images (uses bands and MBBsigma)
input.seamBands = 7;                                    % 'graphcut' only: bands (5 - 7); more bands hide brightness steps better
input.seamBase = 'seam';                                % 'graphcut' only: overall brightness (coarsest band) across the seams
                                                        % 'seam'    - blend near the seams only
                                                        % 'feather' - blend over the whole overlap (strong vignetting, little parallax)
input.blockGains = true;                                % 'graphcut' only: gain per image block, reduces vignetting. true | false

% Rendering panorama
input.heightLimit = 800;                                % Largest image height for the alignment in pixels | Inf - no limit (full size images)
input.widthLimit = 800;                                 % Largest image width for the alignment in pixels | Inf - no limit (full size images)
                                                        % Larger images are reduced to fit both; both Inf - original size
input.renderFullSize = false;                           % Images used for the panorama: true - original images, full size
                                                        % false - reduced images, small and fast
input.panoramaScale = 100;                              % Panorama size in percent of the full size (1 - 100)
input.maxPanoramaWidth = Inf;                           % Largest panorama width in pixels | Inf - no limit
input.maxPanoramaHeight = Inf;                          % Largest panorama height in pixels | Inf - no limit
                                                        % The smallest of the three sizes is used; the aspect ratio is kept.
                                                        % Planar, stereographic and vedutismo panoramas of a rotating camera never exceed 50 MP
input.maxGPUs = Inf;                                    % Largest number of GPUs that render together | Inf - all | 1 - one GPU
                                                        % Only large panoramas use several GPUs; the result is the same
input.planarView = 'center';                            % Planar projection view direction:
                                                        % 'center'    - middle of the panorama (least stretch at the edges)
                                                        % 'minCanvas' - input image that gives the smallest canvas
                                                        % 'reference' - reference image from the bundle adjustment
input.fullPlanarPanorama = true;                        % Planar projection height: true - full panorama (keeps the flared corners)
                                                        % false - crop to about 1.2x the scene height (PTGui-like framing)
input.planarWideAction = 'cylindrical';                 % Planar projection of a panorama of 180 deg or more (does not fit on a plane)
                                                        % 'cylindrical' - warn and render cylindrical | 'warn' - warn and render planar anyway

% Post-processing
input.canvasColor = 'black';                            % Panorama canvas color 'black' | 'white'
input.blackRange = 0;                                   % Minimum dark pixel value to crop panaroma
input.whiteRange = 250;                                 % Minimum bright pixel value to crop panaroma
input.showKeypointsPlot = 0;                            % Display keypoints plot (parfor suppresses this flag, so no use)
input.displayPanoramas = false;                         % Display panoramas in figure
input.showPanoramaImgsNums = true;                     % Draw the image numbers on the annotated panorama 0 | 1 (slow on very large panoramas)
input.showCropBoundingBox = true;                      % Draw the image outlines on the annotated panorama, and the crop box in the figure 0 | 1
input.cropPanorama = false;                             % Crop panorama image 0 | 1
input.imageWrite = true;                                % Write panorama image to disk 0 | 1
input.imageFormat = 'jpg';                              % Format of the saved panoramas: 'jpg' (fast, small) | 'png' (lossless, slow)
                                                        % | 'tif' (lossless, fast, large)
input.jpegQuality = 95;                                 % 'jpg' only: quality 0 - 100
input.writeCommandWindowOutput = true;                  % Write command window output to a file 0 | 1
