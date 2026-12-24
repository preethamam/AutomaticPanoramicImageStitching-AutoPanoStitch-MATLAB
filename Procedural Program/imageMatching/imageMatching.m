function [allMatches, numMatches, tforms, ...
          numMatchesG, concomps, ccBinSizes] = imageMatching(input, numImgs, keypoints, matchesAll, imagesProcessed)
    %IMAGEMATCHING Verify pairwise image matches and find panorama components.
    %
    % Syntax
    %   [allMatches, numMatches, tforms, numMatchesG, concomps, ccBinSizes] = ...
    %       imageMatching(input, numImgs, keypoints, matchesAll, imagesProcessed)
    %
    % Description
    %   Verifies the putative feature matches between image pairs and groups the
    %   images into panoramas:
    %     0) Drops static matches: a caption, logo or time stamp printed on the
    %        images matches itself at the same position in every image.
    %     1) Selects candidate pairs: each image is paired with the mBrownLowe
    %        images it shares the most putative matches with.
    %     2) Fits a robust geometric model (RANSAC or MLESAC) to each candidate
    %        pair in parallel and accepts the pair if it has enough inliers.
    %        Wrong matches that only a distorted model fits are then dropped.
    %     3) Restores weak pairs that close a loop (e.g., a 360 deg panorama).
    %     4) Finds the connected components of the match graph. Each component
    %        with two or more images is a panorama.
    %
    % Inputs
    %   input           - Struct of parameters. Expected fields:
    %                     • mBrownLowe: candidate images per image (Brown-Lowe use 6)
    %                     • useMATLABImageMatching (logical): use estgeotform2d if true
    %                     • imageMatchingMethod: 'ransac'|'mlesac' (when not using MATLAB)
    %                     • inliersConfidence (0-100), maxIter, maxDistance (pixels)
    %                     • showKeypointsPlot (logical): visualize matches (figures
    %                       are not displayed from parfor workers)
    %   numImgs         - Number of images.
    %   keypoints       - 1-by-numImgs cell array; keypoints{i} is M-by-2 [x y].
    %   matchesAll      - numImgs-by-numImgs cell array; for i<j, matchesAll{i,j} is
    %                     K-by-2 putative matches [index_i index_j].
    %   imagesProcessed - 1-by-numImgs cell array of images (used to recognize static
    %                     matches, and for visualization).
    %
    % Outputs
    %   allMatches  - numImgs-by-numImgs cell array; for i<j, K-by-2 inlier matches
    %                 [index_i index_j]. Empty for rejected pairs.
    %   numMatches  - numImgs-by-numImgs matrix; for i<j, inlier counts. Zero for
    %                 rejected pairs and in the lower triangle.
    %   tforms      - numImgs-by-numImgs cell array of 3-by-3 transforms; tforms{i,j}
    %                 maps points in image j to image i, and tforms{j,i} is its
    %                 inverse (i -> j). Empty for rejected pairs.
    %   numMatchesG - Undirected graph of the accepted pairs; nodes are images and
    %                 edge weights are inlier counts.
    %   concomps    - 1-by-numImgs connected component label of each image.
    %   ccBinSizes  - 1-by-C number of images in each connected component.
    %
    % Notes
    %   - Pairs with fewer than 4 putative matches are skipped.
    %   - With ni inliers out of nf putative matches, a pair is accepted if
    %     ni > 8 + 0.3*nf (Brown-Lowe).
    %   - A pair that fails this test is weak if it has at least 30 inliers and
    %     more than 8 + 0.1*nf, counting each distinct match once. A weak pair is
    %     kept only if accepted pairs already connect its two images through at
    %     least 4 links, so it can close a loop but never join two panoramas.
    %   - Pairs are always matched with a projective transform. It fits every camera
    %     motion, which is found later, in the bundle adjustment.
    %
    % See also: estgeotform2d, estimateTransformationRANSAC, estimateTransformationMLESAC,
    %           recognizePanoramas, graph, conncomp

    arguments
        input (1, 1) struct
        numImgs (1, 1) double {mustBeInteger, mustBePositive}
        keypoints cell
        matchesAll cell
        imagesProcessed cell
    end

    % Basic shape validations that depend on runtime values
    if ~isequal(size(matchesAll), [numImgs, numImgs])
        error('imageMatching:InvalidMatchesAllSize', 'matchesAll must be an n-by-n cell array.');
    end

    if numel(keypoints) ~= numImgs
        error('imageMatching:InvalidKeypointsLength', 'keypoints must contain n elements (one per image).');
    end

    if numel(imagesProcessed) ~= numImgs
        error('imageMatching:InvalidImagesLength', 'images must contain n elements (one per image).');
    end

    % Initialize outputs
    allMatches = cell(numImgs);
    numMatches = zeros(numImgs);
    tforms = cell(numImgs, numImgs);

    % Captions and logos printed on the images must not align them
    matchesAll = dropStaticMatches(matchesAll, keypoints, imagesProcessed);

    % Count putative matches per pair
    putativeCount = cellfun(@(x) size(x,1), matchesAll);

    % Top-m candidate selection (Brown-Lowe: m=6)
    m = input.mBrownLowe;
    
    % Symmetric counts matrix
    symCounts = putativeCount + putativeCount';
    symCounts(1:numImgs+1:end) = 0;  % zero diagonal
    
    % Sort each row descending, get top-m indices per row
    [~, sortIdx] = sort(symCounts, 2, 'descend');
    topMIdx = sortIdx(:, 1:min(m, numImgs-1));
    
    % Build candidatePairs via linear indexing
    rowIdx = repmat((1:numImgs)', 1, size(topMIdx, 2));
    candidatePairs = false(numImgs);
    candidatePairs(sub2ind([numImgs, numImgs], rowIdx(:), topMIdx(:))) = true;

    % Symmetrize and keep upper triangular
    candidatePairs = candidatePairs | candidatePairs';
    candidatePairs = triu(candidatePairs, 1);

    % Get linear indices for candidate pairs
    IuptriIdx = find(candidatePairs);
    nPairs = length(IuptriIdx);

    if nPairs == 0
        % No pairs to match (single image): every image is its own component
        numMatchesG = graph(numMatches, 'upper');
        [concomps, ccBinSizes] = conncomp(numMatchesG);
        return;
    end

    % Compute transpose indices for inverse transforms
    [rowIdx, colIdx] = ind2sub([numImgs, numImgs], IuptriIdx);
    IlowtriIdx = sub2ind([numImgs, numImgs], colIdx, rowIdx);

    % Initialize temp storage for parfor
    allMatches_temp = cell(1, nPairs);
    numMatches_temp = zeros(1, nPairs);
    tforms_ij = cell(1, nPairs);
    tforms_ji = cell(1, nPairs);
    isWeak = false(1, nPairs); % fails the match test, but may close a loop
    
    % Print pairwise reduction
    fprintf('Image matching | Top-m filtering: %d pairs instead of %d pairwise image matches (%.1f%% reduction)\n', ...
    nPairs, numImgs*(numImgs-1)/2, 100*(1 - nPairs/(numImgs*(numImgs-1)/2)));

    % Largest side of each image in pixels
    imageDims = cellfun(@(x) max(size(x, 1:2)), imagesProcessed);

    % Images are only needed for plotting: do not send them to the workers otherwise
    if input.showKeypointsPlot ~= 1
        imagesProcessed = cell(1, numImgs);
    end

    % Match candidate image pairs
    parfor i = 1:nPairs

        % IND2SUB converts from a "linear" index into individual
        % subscripts
        [ii, jj] = ind2sub([numImgs, numImgs], IuptriIdx(i));

        % Keypoints matches
        matches = matchesAll{ii, jj};

        % Number of putative matches
        nf = size(matches, 1);

        if nf < 4
            continue;
        end

        % Image matching
        % Filter matches using RANSAC (model maps keypt j to keypt i)

        [inliers, model] = refineMatch(input, keypoints{ii}, keypoints{jj}, matches, ...
            imagesProcessed{ii}, imagesProcessed{jj});

        if input.useMATLABImageMatching == 1
            model = model.A;
        end

        % Number of inliers
        ni = length(inliers);
        
        if ni > 8 + 0.3 * nf
            allMatches_temp{i} = matches(inliers, :);
            numMatches_temp(i) = ni;
            tforms_ij{i} = model;
            tforms_ji{i} = inv(model);
        else
            % Count each match once, in case the matcher lists repeats
            nfU = size(unique(matches, 'rows'), 1);
            niU = size(unique(matches(inliers, :), 'rows'), 1);

            if niU >= 30 && niU > 8 + 0.1 * nfU
                isWeak(i) = true;
                allMatches_temp{i} = matches(inliers, :);
                numMatches_temp(i) = ni;
                tforms_ij{i} = model;
                tforms_ji{i} = inv(model);
            end
        end

        % Drop wrong matches that the homography bent itself to fit
        if ~isempty(allMatches_temp{i})
            isExtreme = findExtremeOutliers(keypoints{ii}(matches(inliers, 1), :), ...
                keypoints{jj}(matches(inliers, 2), :), max(imageDims(ii), imageDims(jj)));

            if any(isExtreme) && nnz(~isExtreme) >= 4
                matches = matches(inliers(~isExtreme), :);
                [inliers, model] = refineMatch(input, keypoints{ii}, keypoints{jj}, matches, ...
                    imagesProcessed{ii}, imagesProcessed{jj});

                if input.useMATLABImageMatching == 1
                    model = model.A;
                end

                if ~isempty(model)
                    matches = matches(inliers, :);
                    tforms_ij{i} = model;
                    tforms_ji{i} = inv(model);
                end

                allMatches_temp{i} = matches;
                numMatches_temp(i) = size(matches, 1);
            end
        end
    end

    % Loop closure: a 360 deg panorama can lose the one pair that closes it
    % when that pair sees close objects (parallax: a single homography fits
    % only part of the matches). The focal length then drifts and both ends
    % show the same scene. Keep a weak pair only if its images are already
    % in the same panorama and at least minHops links apart, so weak pairs
    % never join separate panoramas or add redundant links between neighbours.
    minHops = 4;
    strong = ~isWeak & numMatches_temp > 0;
    G = graph(rowIdx(strong), colIdx(strong), [], numImgs);
    hops = distances(G);
    hops = hops(IuptriIdx).';
    keepWeak = isWeak & isfinite(hops) & hops >= minHops;

    for i = find(keepWeak)
        fprintf('Image matching | Loop closure: kept weak pair %d-%d (%d inliers)\n', ...
            rowIdx(i), colIdx(i), numMatches_temp(i));
    end

    drop = isWeak & ~keepWeak;
    allMatches_temp(drop) = {[]};
    numMatches_temp(drop) = 0;
    tforms_ij(drop) = {[]};
    tforms_ji(drop) = {[]};

    % Populate all matches (upper triangle)
    allMatches(IuptriIdx) = allMatches_temp;

    % Populate number of matches (upper triangle)
    numMatches(IuptriIdx) = numMatches_temp;

    % Populate transforms: upper triangle j -> i, lower triangle i -> j
    tforms(IuptriIdx) = tforms_ij;
    tforms(IlowtriIdx) = tforms_ji;

    % Find connected components of image matches
    numMatchesG = graph(numMatches, 'upper');
    [concomps, ccBinSizes] = conncomp(numMatchesG);
end

%--------------------------------------------------------------------------------------------------------
% Auxiliary functions
%--------------------------------------------------------------------------------------------------------
function matchesAll = dropStaticMatches(matchesAll, keypoints, images)
    %DROPSTATICMATCHES Remove matches of captions and logos printed on the images.
    %
    % Syntax
    %   matchesAll = dropStaticMatches(matchesAll, keypoints, images)
    %
    % Description
    %   A caption, scale bar, logo or time stamp is at the same pixels in every
    %   image. Its matches do not move, agree perfectly, and can outnumber the
    %   matches of the scene. RANSAC then returns the identity and all images are
    %   stacked on top of each other. Matches that move less than 1 pixel are
    %   removed if the two images do not look alike when laid on top of each other.
    %   Images that do look alike (duplicates, camera at rest) keep all matches.
    %
    % Inputs
    %   matchesAll - N-by-N cell array; for i<j, K-by-2 matches [index_i index_j].
    %   keypoints  - 1-by-N cell array; keypoints{i} is M-by-2 [x y].
    %   images     - 1-by-N cell array of images.
    %
    % Outputs
    %   matchesAll - Same cell array without the static matches.
    %
    % Notes
    %   - On 169 image sets the correlation was 0.997 or more for duplicates and
    %     nearly unmoved images, and below 0.5 for images that share a caption.

    arguments
        matchesAll cell
        keypoints cell
        images cell
    end

    maxShift = 1;         % pixels; a static match moves less than this
    minStatic = 8;        % fewer static matches cannot link two images
    minSimilarity = 0.9;  % correlation of two images that really coincide

    small = cell(1, numel(images)); % reduced gray images, made when needed
    nPairs = 0;
    nDropped = 0;

    for p = find(~cellfun(@isempty, matchesAll(:))).'
        [i, j] = ind2sub(size(matchesAll), p);
        matches = matchesAll{p};
        shift = vecnorm(keypoints{i}(matches(:, 1), :) - keypoints{j}(matches(:, 2), :), 2, 2);
        isStatic = shift < maxShift;

        if nnz(isStatic) < minStatic || ~isequal(size(images{i}, 1:2), size(images{j}, 1:2))
            continue;
        end

        for k = [i, j]
            if isempty(small{k})
                small{k} = imresize(im2single(im2gray(images{k})), 0.25, 'box');
            end
        end

        if corr2(small{i}, small{j}) < minSimilarity
            matchesAll{p} = matches(~isStatic, :);
            nPairs = nPairs + 1;
            nDropped = nDropped + nnz(isStatic);
        end
    end

    if nPairs > 0
        fprintf('Image matching | Ignored %d static matches (caption or logo) in %d image pairs\n', ...
            nDropped, nPairs);
    end
end

function isExtreme = findExtremeOutliers(P1, P2, imageDim)
    %FINDEXTREMEOUTLIERS Find wrong matches among the inliers of a homography.
    %
    % Syntax
    %   isExtreme = findExtremeOutliers(P1, P2, imageDim)
    %
    % Description
    %   When two images overlap in a narrow strip, the matches hardly constrain
    %   the 8 parameters of a homography. It can squash the image to pass through
    %   a wrong match far away, which then counts as an inlier. The rotation model
    %   of the bundle adjustment cannot do that, and the wrong match spoils it.
    %   A similarity (shift, rotation, scale) cannot bend either. It is fitted to
    %   the majority of the matches, and matches far away from it are wrong.
    %
    % Inputs
    %   P1       - K-by-2 matched points [x y] in image i.
    %   P2       - K-by-2 matched points [x y] in image j.
    %   imageDim - Largest side of the two images in pixels.
    %
    % Outputs
    %   isExtreme - K-by-1 logical, true for wrong matches.
    %
    % Notes
    %   - On 169 image sets correct matches were at most 0.24 of the image size
    %     away from the similarity, also with parallax and wide angles. Wrong
    %     matches were at least 0.55 away.

    arguments
        P1 (:, 2) double
        P2 (:, 2) double
        imageDim (1, 1) double {mustBePositive}
    end

    maxOffset = 0.4;  % of the image size
    numTrials = 500;  % similarities tried, each from two matches

    % As complex numbers, a similarity is z1 = s*z2 + t
    z1 = complex(P1(:, 1), P1(:, 2));
    z2 = complex(P2(:, 1), P2(:, 2));
    K = numel(z1);
    isExtreme = false(K, 1);

    % Own random stream: repeatable, and the global stream is not changed
    stream = RandStream('twister', 'Seed', 0);
    a = randi(stream, K, 1, numTrials);
    b = randi(stream, K, 1, numTrials);
    valid = abs(z2(a) - z2(b)) > 1;
    a = a(valid);
    b = b(valid);

    if isempty(a)
        return;
    end

    % Similarity with the smallest median error
    s = (z1(a) - z1(b)) ./ (z2(a) - z2(b));
    t = z1(a) - s .* z2(a);
    err = abs(z1 - (z2 * s.' + t.'));
    [medErr, best] = min(median(err, 1));
    err = err(:, best);

    % Least-squares fit to the matches near it
    near = err <= max(3 * medErr, 3);

    if nnz(near) >= 3
        x = [z2(near), ones(nnz(near), 1)] \ z1(near);
        err = abs(z1 - (z2 * x(1) + x(2)));
    end

    isExtreme = err > maxOffset * imageDim;
end

function [inliers, model] = refineMatch(input, P1, P2, matches, image1, image2)
    %REFINEMATCH Robustly fit geometric model and return inlier indices.
    %
    % Syntax
    %   [inliers, model] = refineMatch(input, P1, P2, matches, image1, image2)
    %
    % Description
    %   Given candidate matches between keypoints P1 (image i) and P2 (image j),
    %   estimate a projective transform mapping P2->P1 using either MATLAB's
    %   estgeotform2d or custom RANSAC/MLESAC, then return the indices of inliers
    %   among the putative matches. Optionally visualizes original, putative, and
    %   inlier matches when input.showKeypointsPlot is enabled.
    %
    % Inputs
    %   input   - Parameter struct (see imageMatching). Key fields used here:
    %             • useMATLABImageMatching (logical)
    %             • inliersConfidence, maxIter, maxDistance
    %             • imageMatchingMethod: 'ransac'|'mlesac' (if not using MATLAB)
    %             • showKeypointsPlot (logical)
    %   P1      - M1-by-2 keypoints [x y] from image i.
    %   P2      - M2-by-2 keypoints [x y] from image j.
    %   matches - K-by-2 putative index pairs referencing rows of P1 and P2.
    %   image1  - Image i (used only for visualization).
    %   image2  - Image j (used only for visualization).
    %
    % Outputs
    %   inliers - Row indices into matches that are inliers.
    %   model   - Transform mapping P2->P1: a 3-by-3 matrix, or a geometric
    %             transformation object when using estgeotform2d. Empty if the
    %             custom RANSAC finds no model.
    %
    % Notes
    %   - The caller converts an estgeotform2d object to a matrix (model.A).
    %   - For custom matching, the selected method is estimateTransformationRANSAC
    %     or estimateTransformationMLESAC depending on input.imageMatchingMethod.
    %   - Visualization uses montage and showMatchedFeatures.
    arguments
        input (1, 1) struct
        P1 (:, 2) double
        P2 (:, 2) double
        matches (:, 2) double {mustBeInteger, mustBePositive}
        image1 {mustBeNumericOrLogical}
        image2 {mustBeNumericOrLogical}
    end

    % Validate index ranges if matches are present
    if ~isempty(matches)

        if max(matches(:, 1)) > size(P1, 1) || max(matches(:, 2)) > size(P2, 1)
            error('refineMatch:MatchIndexOutOfBounds', 'Match indices exceed keypoint array sizes.');
        end

    end

    % Matched points
    matchedPts_1 = P1(matches(:, 1), :);
    matchedPts_2 = P2(matches(:, 2), :);

    % Estimate the projective transformation using the RANSAC or MLESAC
    if input.useMATLABImageMatching == 1
        % Estimate the transformation matrix
        [model, inliers, ~] = estgeotform2d(matchedPts_2, matchedPts_1, 'projective', ...
            'Confidence', input.inliersConfidence, 'MaxNumTrials', input.maxIter, ...
            'MaxDistance', input.maxDistance);
    else

        switch input.imageMatchingMethod
            case 'ransac'
                [model, inliers] = estimateTransformationRANSAC(matchedPts_2, matchedPts_1, ...
                    'projective', input);
            case 'mlesac'
                [model, inliers] = estimateTransformationMLESAC(matchedPts_2, matchedPts_1, ...
                    'projective', input);
            otherwise
                error('Valid image matching method is required.')
        end

    end

    % Find inliers
    inliers = find(inliers);

    % Plot of the feature matches
    if (input.showKeypointsPlot == 1)
        figure(1);
        subplot(1, 3, 1)
        montage({image1, image2});
        title('Original Images')

        subplot(1, 3, 2)
        showMatchedFeatures(image1, image2, matchedPts_1, matchedPts_2, 'montage')
        title('Putative Matches')

        subplot(1, 3, 3)
        showMatchedFeatures(image1, image2, matchedPts_1(inliers, :), matchedPts_2(inliers, :), 'montage')
        title('Inlier Matches')
    end

end
