# AutoPanoStitch: An automatic panorama stitching MATLAB package

[![View Automatic panoramic image stitcher (AutoPanoStitch) on File Exchange](https://www.mathworks.com/matlabcentral/images/matlab-file-exchange.svg)](https://www.mathworks.com/matlabcentral/fileexchange/105850-automatic-panoramic-image-stitcher-autopanostitch) [![Open in MATLAB Online](https://www.mathworks.com/images/responsive/global/open-in-matlab-online.svg)](https://matlab.mathworks.com/open/github/v1?repo=preethamam/AutomaticPanoramicImageStitching-AutoPanoStitch-MATLAB)

AutoPanoStitch is an automatic panorama stitching package which is native to MATLAB that detects and matches local features (SIFT, vl_SIFT, HARRIS, FAST, SURF, BRISK, ORB and KAZE), estimates transformations via RANSAC/MLESAC, and refines camera parameters with bundle adjustment. It supports planar, cylindrical, spherical, equirectangular (360x180), and stereographic projections, can identify multiple panoramas in a set, and uses gain compensation and multiband blending for seamless composites. The pipeline is parallel-ready and highly configurable to balance speed and accuracy, with a simple entry script (main.m) and sample datasets to help you get started quickly. AutoPanoStitch mainly follows the routine described in the paper [Automatic Panoramic Image Stitching using Invariant Features](https://link.springer.com/article/10.1007/s11263-006-0002-3) by Brown and Lowe, which is also used by [AutoStitch](https://matthewalunbrown.com/autostitch/autostitch.htm) and many other commercial image stitching software. AutoPanoStitch routines are written from scratch except keypoints extractors. Although native to the MATLAB, most of the routines are optimized to speedup gains.

# Stitched images 1:

| Type           | Images                              |
| -------------- | ----------------------------------- |
| Stitched image | ![pano_full](assets/church_01.jpeg) |
| Crop box       | ![pano_bbox](assets/church_02.jpeg) |
| Cropped image  | ![pano_crop](assets/church_03.jpeg) |

# Stitched images 2:

| Type           | Images                                    |
| -------------- | ----------------------------------------- |
| Stitched image | ![result_26](assets/grand_canyon_01.jpeg) |
| Cropped image  | ![cropped](assets/grand_canyon_02.jpeg)   |

# Requirements

* MATLAB (developed and tested with R2025b)
* Computer Vision Toolbox
* Image Processing Toolbox
* Parallel Computing Toolbox
* Statistics and Machine Learning Toolbox

# Run command

Please use the `main.m` to run the program. Change the `folderPath      = '../../../Data/Generic';` to your desired folder path. Also, change the `folderName      = '';` to a valid name. You can download the whole Generic folder datasets in [AutoPanoStitch Stitching Datasets Compilation](https://1drv.ms/f/s!AlFYM4jwmzqrtaBpxVMpJegvN9QVZw?e=UIaYug).

Features can be matched in two ways:

* Pairwise (`input.matchFeaturesPairwise = 1`, default): matches the images pair by pair and needs no extra files.
* Global (`input.matchFeaturesPairwise = 0`): matches the features of all images together, as in AutoStitch. `input.k` applies only to this mode. It uses a compiled MEX file for 64-bit Windows, which needs `opencv_world4120.dll`. The DLL (about 61 MB, from [OpenCV 4.12.0](https://github.com/opencv/opencv/releases/tag/4.12.0)) is in `Procedural Program/mex` and is stored with [Git LFS](https://git-lfs.com):
  * Cloning: install Git LFS before you clone. In an existing clone, run `git lfs install` and then `git lfs pull`.
  * Downloading a ZIP file: the ZIP contains only a small placeholder (about 130 bytes) instead of the DLL. Download `opencv_world4120.dll` from the assets of [release 3.2.3](https://github.com/preethamam/AutomaticPanoramicImageStitching-AutoPanoStitch-MATLAB/releases/tag/3.2.3) and replace the placeholder in `Procedural Program/mex`.

Below is the full list of the input variables. Change the hyper parameters accordingly if needed. But it is not required though.

```matlab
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
input.ApproxNumTables = 8;                              % Binary features number of tables; 16 is also fine
input.ApproxBitsPerKey = 24;                            % Binary features per key bits; 32 is also fine
input.ApproxProbes = 8;                                 % Binary features number of probes; 16 is also fine

% Image matching                                        (RANSAC/MLESAC) MLESAC - recommended
input.useMATLABImageMatching = 0;                       % Use MATLAB default estgeotform2d function: 0-off | 1-on
input.imageMatchingMethod = 'ransac';                   % 'ransac' | 'mlesac'. RANSAC or MLESAC. Both gives consistent matches.
                                                        % MLESAC - recommended. As it has some tight bounds and validation checks.
input.mBrownLowe = 6;                                   % Potential image matches (Brown-Lowe use m = 6)

% RANSAC execution time for projective case is ~1.35 times higher than MLESAC.
input.maxIter = 1000;                                    % RANSAC/MLESAC maximum iterations
input.maxDistance = 3.5;                                % Maximum distance (pixels) increase this to get more matches. Default: 1.5
                                                        % For large image RANSAC/MLESAC requires maxDistance 1-3+ pixels
                                                        % more than the default value of 3.5 pixels.
input.inliersConfidence = 99.9;                         % Inlier confidence [0, 100]
input.transformationType = 'projective';                % Motion model: 'projective'
input.showAdjacencyGraph = false;                       % Display image matching graph

% Bundle adjustment (BA)
input.maxIterLM = 100;                                   % Maximum Levenberg-Marquardt iterations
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
input.AutoPlanar = true;                                % Check for planar or rotation panorama

% Gain compensation
input.gainCompensation = 1;                             % 1 - on | 0 - off
input.sigmaN = 10;                                      % Standard deviations of the normalised intensity error
input.sigmag = 0.1;                                     % Standard deviations of the gain

% Blending
input.blending = 'multiband';                           % 'multiband' | 'linear' | 'none'
input.bands = 3;                                        % bands (2 - 6 is enough)
input.MBBsigma = 1;                                     % Multi-band Gaussian sigma

% Rendering panorama
input.resizeImage = 1;                                  % Resize input images
input.heightLimit = 800;                                % Resize bounding box input image height
input.widthLimit = 800;                                 % Resize bounding box input image width
input.resizeStitchedImage = 0;                          % Resize stitched image
input.panorama2DisplaynSave = ...                       % "planar" | "cylindrical" | "spherical" | "equirectangular" | "stereographic" | Use:[]
"spherical";                                            % ["planar", "cylindrical", "spherical", ...
                                                        % "equirectangular", "stereographic"];
input.planarView = 'center';                            % Planar projection view direction:
                                                        % 'center'    - middle of the panorama (least stretch at the edges)
                                                        % 'minCanvas' - input image that gives the smallest canvas
                                                        % 'reference' - reference image from the bundle adjustment
input.fullPlanarPanorama = true;                        % Planar projection height: true - full panorama (keeps the flared corners)
                                                        % false - crop to about 1.2x the scene height (PTGui-like framing)
input.planarWideAction = 'cylindrical';                 % Planar projection of a panorama of 180 deg or more (does not fit on a plane)
                                                        % 'cylindrical' - warn and render cylindrical | 'warn' - warn and render planar anyway
input.useMATLABImwarp = false;                          % Use MATLAB imwarp function for image transformation false - off | true - on

% Post-processing
input.canvasColor = 'black';                            % Panorama canvas color 'black' | 'white'
input.blackRange = 0;                                   % Minimum dark pixel value to crop panaroma
input.whiteRange = 250;                                 % Minimum bright pixel value to crop panaroma
input.showKeypointsPlot = 0;                            % Display keypoints plot (parfor suppresses this flag, so no use)
input.displayPanoramas = true;                          % Display panoramas in figure
input.showPanoramaImgsNums = false;                     % Display the panorama images with numbers after tranform 0 or 1
input.showCropBoundingBox = false;                      % Display cropping bounding box 0 | 1
input.cropPanorama = false;                             % Crop panorama image 0 | 1
input.imageWrite = false;                               % Write panorama image to disk 0 | 1
input.writeCommandWindowOutput = true;                  % Write command window output to a file 0 | 1
```

# Note

This program produces `planar`, `cylindrical`, `spherical`, `equirectangular (360x180)` and `stereographic` inputs for feature extraction, matching and image matching should be selected. Generally, SO(3) formulation works well on `planar`, `cylindrical` or `spherical` projections with `projective` transformation should work well in most of the cases. However, some panoramas specifically looks good in `affine`/`rigid`/`similarity`/`translation` transformations, e.g. flatbed scanner or whiteboard (`affine` works well too) images. However, using these motion models cannot be directly used with SO(3) formulation and requires a separate formulation accordingly.

For a camera that moves over a flat scene (e.g. flatbed scans, whiteboards or walls), set `input.AutoPlanar = true`. The bundle adjustment then detects this case automatically and switches from the rotation model to a planar homography model. If the planar solution is degenerate, the rotation model is kept.

A `planar` projection cannot show a panorama that spans 180 degrees or more. By default, such panoramas are rendered as `cylindrical` with a warning (see `input.planarWideAction`). Use `input.planarView` and `input.fullPlanarPanorama` to control the view direction and the height of the planar canvas.

Currently, planar, cyclindrical, spherical, equirectangular (360x180) and stereographic (planet) projections stitching is supported in this version and can recognize multiple panoramas. This work is in progress, further improvements such as the inclusion of other projections, and runtime speed optimization will be made in the future.

Based on the extensive tests on the [AutoPanoStitch Stitching Datasets Compilation](https://1drv.ms/f/s!AlFYM4jwmzqrtaBpxVMpJegvN9QVZw?e=UIaYug) datasets, AutoPanoStitch's robustness and stability to stitch images are comparable to AutoStitch or Microsoft Image Composite Editor, which automatically stitches challenging panoramas. The bundle adjustment has been rewritten for better runtime and robustness (see [Version history](#version-history)). Lastly, on many occasions, PTGui, OpenPano, and OpenCV's stitching module fail to stitch autonomously.

# Image stitching/panorama datasets

Creating image stitching datasets takes a lot of time and effort. During my Ph.D. days, I tried to compile datasets that were comprehensive to have `planar`, `cylindrical`, `spherical`, and full view `360 x 180-degree` panoramas. These datasets posed a real challenge to the automatic stitching method. If all these datasets are stitched well, it definitely shows the robustness of your stitching method.

All these datasets are public! Some of them were from my Ph.D. studies (especially on cracks) and most of them were downloaded from the internet. I do not remember the individual names of the dataset providers. But I acknowledge their work and I am thankful to all of them! I hope you appreciate their efforts in making these datasets public to advance the research!

Below are some samples from the datasets. There are 150+ `panorama` or `image stitching/registration` datasets in total. You can download them in [AutoPanoStitch Stitching Datasets Compilation](https://1drv.ms/f/s!AlFYM4jwmzqrtaBpxVMpJegvN9QVZw?e=UIaYug). Please note that this dataset compilation is more aligned towards the qualitative analysis of the image stitching problem. For quantitative analaysis, I recommend using [Quantitative Image Stitching Datasets](https://github.com/visionxiang/Image-Stitching-Dataset). If I come across any interesting and challenging datasets, I will expand this compilation.

| Type         | Images                                                                 |
| ------------ | ---------------------------------------------------------------------- |
| CMU          | ![dataset_samples_CMU0](assets/dataset_samples_CMU0.png)               |
| Grand Canyon | ![dataset_samples_grandcanyon](assets/dataset_samples_grandcanyon.png) |
| Shanghai     | ![dataset_samples_shanghai](assets/dataset_samples_shanghai.png)       |
| UCSB         | ![dataset_samples_ucsb4](assets/dataset_samples_ucsb4.png)             |
| Yellowstone  | ![dataset_samples_yellowstone](assets/dataset_samples_yellowstone.png) |
| Rio          | ![dataset_samples_rio](assets/dataset_samples_rio.png)                 |

## Known issues

1. Bundle adjustment is vectorized, but it is still incremental: images are added one at a time and all cameras are re-optimized after each addition. Therefore, the runtime grows with the number of images and it can be slow for very large image sets. Note that PTGUI and AutoStitch's bundler is the fastest. However, they do not have the customization capabilities.
2. Native implementation of feature matching for non-binary (SIFT, SURF, etc.) and binary (ORB, BRISK, etc.) features is slow when compared to the MATLAB's `matchFeatures`. However, one can select the default MATLAB's `matchFeatures` in the input file by setting both `input.matchFeaturesPairwise = 1` and `input.useMATLABFeatureMatch = 1`.
3. Some panoramas around 6-8% in the [AutoPanoStitch Stitching Datasets Compilation](https://1drv.ms/f/s!AlFYM4jwmzqrtaBpxVMpJegvN9QVZw?e=UIaYug) datasets have some artifacts. This might be due to parallax: when the camera moves between the shots, near and far objects shift by different amounts, and neither a single homography nor a rotation-only camera model can align both. This shows up as ghosting or misaligned seams, mostly on close objects. Another possible reason is that global bundle adjustment can diverge or settle in poor minima as drift accumulates due to the poor initialization of R, K and f. Especially, the quality of homography matrices affects the focal length estimation and thereby the camera parameters. It could also be that large images are aggressively downscaled in this implementation to speed up the stitching. However, this behavior is observed in OpenCV stitching module and OpenPano as well on full scale images. Therefore, the features and image matching quality matters the most.
4. Some panoramas degrade when MATLAB's default `matchFeatures()` and `estgeotform2d()` functions are used. Plausibly, these functions are more conservative and strict in matching the features and estimating the homography matrices. The routines written from scratch in this package are slightly more liberal and generally keep more matches. Fewer matches can leave image pairs weakly connected or unconnected, and the bundle adjustment cannot fully recover from that. Both options should produce good panoramas in most cases, so test both on your specific datasets. Use `input.useMATLABFeatureMatch` (applies when `input.matchFeaturesPairwise = 1`) and `input.useMATLABImageMatching` to switch between them.

## Version history

* [AutoPanoStitch release 3.2.3](https://github.com/preethamam/AutomaticPanoramicImageStitching-AutoPanoStitch-MATLAB/releases/tag/3.2.3): Added `opencv_world4120.dll`, which global feature matching needs on 64-bit Windows, to the repository (with Git LFS) and to the release assets. No code changes.
* [AutoPanoStitch release 3.2.2](https://github.com/preethamam/AutomaticPanoramicImageStitching-AutoPanoStitch-MATLAB/releases/tag/3.2.2): Changed the thumbnail image on the MATLAB File Exchange page. No code changes.
* [AutoPanoStitch release 3.2.1](https://github.com/preethamam/AutomaticPanoramicImageStitching-AutoPanoStitch-MATLAB/releases/tag/3.2.1): Documentation only, no code changes. Updated the MATLAB File Exchange title and link, corrected the list of feature detectors, and noted the MATLAB release used for testing.
* [AutoPanoStitch release 3.2.0](https://github.com/preethamam/AutomaticPanoramicImageStitching-AutoPanoStitch-MATLAB/releases/tag/3.2.0):
  * Bundle adjustment: rewritten as `bundleAdjustmentRKfFast` (rotation and focal length) and `bundleAdjustmentHFast` (planar homography). Both compute the residuals and Jacobians in vectorized form. New safeguards prevent the focal length from collapsing, which used to produce tiny or distorted panoramas.
  * Planar scenes: `input.AutoPlanar` detects a camera moving over a flat scene and switches to the planar model.
  * Image matching: `imageMatching` now also finds the individual panoramas. It keeps a weak image pair when that pair closes a loop, e.g. in a 360-degree panorama.
  * Rendering: added `input.planarView`, `input.fullPlanarPanorama` and `input.planarWideAction` for planar projections. The cut of a wrap-around panorama is placed in a gap between the images when there is one, and the canvas is never wider than 360 degrees. Planar and stereographic panoramas above 50 megapixels are scaled down instead of cropped.
  * Annotations: image outlines continue correctly across the cut of a 360-degree panorama. Line width and font size scale with the image size.
  * Straightening: vertical panoramas (camera tilting up and down) are now straightened as well.
  * Image loading: added `input.imageAutoOrientation` to turn the EXIF-based rotation on or off. Resizing now keeps the aspect ratio of every image.
  * Defaults: `input.maxIter` is now 1000 and `input.MaxMatches` is 500.
  * Fixed `matchFeaturesScratch` failing with the `'Exhaustive'` method on non-binary features such as SIFT.
  * The Optimization Toolbox is no longer required.
  * Code quality: functions validate their inputs with `arguments` blocks and have MATLAB-style help, e.g. `help matchFeaturesScratch`.
  * Upgrading: `input.forcePlanarScan` and `input.resizeImagePanoramaCluster` were removed. If you use your own `inputs.m`, add the new options listed above.
* [AutoPanoStitch release 3.0.0](https://github.com/preethamam/AutomaticPanoramicImageStitching-AutoPanoStitch-MATLAB/releases) and later releases: Bundle adjustment optimization was performed to solve for all of the camera parameters, [θ1,θ2,θ3,f], jointly.
* [AutoPanoStitch release 2.9.2](https://github.com/preethamam/AutomaticPanoramicImageStitching-AutoPanoStitch-MATLAB/releases/tag/2.9.2) and earlier releases: Bundle adjustment optimization was performed on the homography matrix.

## Citation

### Original work

1. Brown, Matthew, and David G. Lowe. "Automatic panoramic image stitching using invariant features." International journal of computer vision 74 (2007): 59-73.
2. Brown, Matthew, and David G. Lowe. "Recognising panoramas." In ICCV, vol. 3, p. 1218. 2003.

```bibtex
@article{brown2007automatic,
  title={Automatic panoramic image stitching using invariant features},
  author={Brown, Matthew and Lowe, David G},
  journal={International journal of computer vision},
  volume={74},
  pages={59--73},
  year={2007},
  publisher={Springer}
}

@inproceedings{brown2003recognising,
  title={Recognising panoramas.},
  author={Brown, Matthew and Lowe, David G and others},
  booktitle={ICCV},
  volume={3},
  pages={1218},
  year={2003}
}
```

### Cracks change detection datasets

Image stitching datasets for cracks are made available to the public. If you use the dataset related to the cracks in this compilation in your research, please use the following BibTeX entry to cite:

```bibtex
@PhdThesis{preetham2021vision,
author = {{Aghalaya Manjunatha}, Preetham},
title = {Vision-Based and Data-Driven Analytical and Experimental Studies into Condition Assessment and Change Detection of Evolving Civil, Mechanical and Aerospace Infrastructures},
school =  {University of Southern California},
year = 2021,
type = {Dissertations & Theses},
address = {3550 Trousdale Parkway Los Angeles, CA 90089},
month = {December},
note = {Condition assessment, Crack localization, Crack change detection, Synthetic crack generation, Sewer pipe condition assessment, Mechanical systems defect detection and quantification}
}
```

# Licensing

The original implementation of the automatic panaroma stitching by Dr. Matthew Brown was written in C++ and licensed under the University of British Columbia. This is being programmed and made available to public for academic and research purposes only. Please cite the relevant citations as provided in the main file.

# Acknowledgements

I express my sincere gratitude to Dr. Matthew Brown for his invaluable time in discussion and who provided clarifications on many questions. In addition, I am thankful to all the authors who made their image stitching datasets public.

# Feedback

Please rate and provide feedback for the further improvements.
