function [bundlerTformsAll, finalrefIdxsAll, panoIndices, concomps, panaromaCCs, connCompsNumber] = recognizePanoramas(input, ...
        numMatchesAll, matchesAll, keypointsAll, imageSizesAll, initialTformsAll, ...
        numMatchesG, concomps, ccBinSizes)
    %RECOGNIZEPANORAMAS Run bundle adjustment on each panorama of an image set.
    %
    % Syntax
    %   [bundlerTformsAll, finalrefIdxsAll, panoIndices, concomps, panaromaCCs, connCompsNumber] = ...
    %       recognizePanoramas(input, numMatchesAll, matchesAll, keypointsAll, imageSizesAll, initialTformsAll, ...
    %                          numMatchesG, concomps, ccBinSizes)
    %
    % Description
    %   Each connected component of the match graph is one panorama. The components
    %   come from imageMatching. For every component with more than one image, this
    %   function selects the matches of its images and refines the cameras with
    %   bundleAdjustmentRKfFast. Components with a single image are skipped.
    %
    % Inputs
    %   input            - Struct with the fields:
    %                        maxIterLM, lambda, sigmaHuber, verboseLM, MaxMatches,
    %                        residualOneDirection, cameraMotion - options of
    %                          bundleAdjustmentRKfFast
    %                        focalEstimateMethod, verboseInitRKf - options of
    %                          initializeCameraMatrices
    %                        showAdjacencyGraph - true: plot the match counts and graph
    %   numMatchesAll    - N-by-N upper-triangular matrix of inlier match counts.
    %   matchesAll       - N-by-N cell array; for i<j, {i,j} is M-by-2 inlier matches
    %                      [index_i index_j].
    %   keypointsAll     - Cell vector with the N keypoint arrays, rows [x y].
    %   imageSizesAll    - N-by-3 array of [height width channels].
    %   initialTformsAll - N-by-N cell array of 3-by-3 transforms; {i,j} maps image j
    %                      to image i.
    %   numMatchesG      - Graph of the image matches (used for display).
    %   concomps         - 1-by-N connected component label of each image.
    %   ccBinSizes       - Number of images in each connected component.
    %
    % Outputs
    %   bundlerTformsAll - Cell array; {c} is the camera struct array of component c
    %                      (see bundleAdjustmentRKfFast).
    %   finalrefIdxsAll  - Reference image of each component, as an index into the
    %                      images of that component (panoIndices{c}).
    %   panoIndices      - Cell array; {c} lists the image indices of component c.
    %   concomps         - Same as the input.
    %   panaromaCCs      - Labels of the components with more than one image.
    %   connCompsNumber  - Number of connected components, single images included.
    %
    % Notes
    %   - The first three outputs are indexed by component label. Single-image
    %     components before the last panorama have empty cells and reference 0.
    %
    % See also: imageMatching, bundleAdjustmentRKfFast, straightening

    arguments
        input (1, 1) struct
        numMatchesAll (:, :) {mustBeNumeric, mustBeFinite, mustBeNonnegative}
        matchesAll (:, :) cell
        keypointsAll cell
        imageSizesAll (:, 3) {mustBeNumeric, mustBeFinite, mustBeNonnegative}
        initialTformsAll (:, :) cell
        numMatchesG {mustBeA(numMatchesG, {'graph', 'digraph'})}
        concomps (1, :) double {mustBeInteger, mustBePositive}
        ccBinSizes (1, :) double {mustBeInteger, mustBeNonnegative}
    end

    % Cross-array consistency checks
    N = size(numMatchesAll, 1);

    % Image matches check
    if sum(sum(numMatchesAll)) == 0
        warning('No images matched.')
    end

    if size(numMatchesAll, 2) ~= N
        error('recognizePanoramas:SquareMatches', 'numMatchesAll must be a square N-by-N matrix.');
    end

    if ~isequal(size(matchesAll), [N N])
        error('recognizePanoramas:SizeMismatch', 'matchesAll must be N-by-N cells consistent with numMatchesAll.');
    end

    if ~isequal(size(initialTformsAll), [N N])
        error('recognizePanoramas:SizeMismatch', 'initialTformsAll must be N-by-N cells consistent with numMatchesAll.');
    end

    if ~(isvector(keypointsAll) && numel(keypointsAll) == N)
        error('recognizePanoramas:KeypointsSize', 'keypointsAll must be a vector cell array with N elements.');
    end

    if size(imageSizesAll, 1) ~= N || size(imageSizesAll, 2) ~= 3
        error('recognizePanoramas:ImageSizesSize', 'imageSizesAll must be N-by-3 [height width channels].');
    end

    % Validate required fields in input struct
    reqFields = ["maxIterLM", "lambda", "sigmaHuber", "verboseLM"];
    missing = reqFields(~isfield(input, reqFields));

    if ~isempty(missing)
        error('recognizePanoramas:MissingField', 'Missing required input fields: %s', strjoin(missing, ', '));
    end

    % Validate types/values
    if ~(isscalar(input.maxIterLM) && isnumeric(input.maxIterLM) && isfinite(input.maxIterLM) && input.maxIterLM > 0 && mod(input.maxIterLM, 1) == 0)
        error('recognizePanoramas:InvalidMaxIter', 'input.maxIterLM must be a positive integer scalar.');
    end

    if ~(isscalar(input.lambda) && isnumeric(input.lambda) && isfinite(input.lambda) && input.lambda > 0)
        error('recognizePanoramas:InvalidLambda', 'input.lambda must be a positive numeric scalar.');
    end

    if ~(isscalar(input.sigmaHuber) && isnumeric(input.sigmaHuber) && isfinite(input.sigmaHuber) && input.sigmaHuber > 0)
        error('recognizePanoramas:InvalidSigma', 'input.sigmaHuber must be a positive numeric scalar.');
    end

    if ~(islogical(input.verboseLM) && isscalar(input.verboseLM))
        error('recognizePanoramas:InvalidVerbose', 'input.verboseLM must be a logical scalar.');
    end

    % Components with any image, and with more than one image
    panaromaCCsAll = find(ccBinSizes >= 1);
    panaromaCCs = find(ccBinSizes > 1);
    connCompsNumber = numel(panaromaCCsAll);

    fprintf('Found %i panorama images set(s).\n', connCompsNumber);

    % Show graphs
    if input.showAdjacencyGraph
        showAdjacencyGraphs(numMatchesAll, numMatchesG);
    end

    % Initialize
    bundlerTformsAll = cell(numel(panaromaCCs), 1);
    finalrefIdxsAll = zeros(numel(panaromaCCs), 1);
    panoIndices = cell(numel(panaromaCCs), 1);

    for i = 1:connCompsNumber
        idxs = find(concomps == i);

        % Get panorama matches
        numMatches = numMatchesAll(idxs, idxs);

        % Panorama image matches check
        if sum(sum(numMatches)) == 0
            warning('No panorama images matched')
        end

        if isscalar(idxs)
            % Skip bundle adjustment for single-image panorama
            warning('Skipping bundle adjustment as only one image found');
            continue;
        end

        % Store panorama image indices
        panoIndices{i} = idxs;

        % Get the keypoints, image sizes, matches and initial transformation
        % matrices of these images
        keypoints = keypointsAll(idxs);
        imageSizes = imageSizesAll(idxs, :);
        matches = matchesAll(idxs, idxs);
        initialTforms = initialTformsAll(idxs, idxs);

        % Perform bundle adjustment
        BAtic = tic;
        [bundlerTforms, finalrefIdxs] = bundleAdjustmentRKfFast(input, numMatches, matches, keypoints, ...
            imageSizes, initialTforms, ...
            'MaxLMIters', input.maxIterLM, 'Lambda0', input.lambda, ...
            'SigmaHuber', input.sigmaHuber, 'Verbose', input.verboseLM, ...
            'OneDirection', input.residualOneDirection, ...
            'MaxMatches', input.MaxMatches,...
            'CameraMotion', input.cameraMotion);

        fprintf('Final alignment (Bundle adjustment): %f seconds\n', toc(BAtic));

        % Store the cameras and the reference index
        bundlerTformsAll{i} = bundlerTforms;
        finalrefIdxsAll(i) = finalrefIdxs;
    end

end

function showAdjacencyGraphs(numMatchesAll, numMatchesG)
    % SHOWADJACENCYGRAPHS Display adjacency matrix and corresponding graph.
    %
    %   showAdjacencyGraphs(numMatchesAll, numMatchesG) displays two figures:
    %     - an image of the adjacency/match-count matrix `numMatchesAll` using
    %       `imagesc`, and
    %     - a graph visualization created from the `numMatchesG` graph object.
    %
    % Inputs:
    %   numMatchesAll - N-by-N numeric matrix of match counts (nonnegative,
    %                   finite values expected)
    %   numMatchesG   - A `graph` or `digraph` object representing image
    %                   connectivity (used with `plot`).
    %
    % Example:
    %   G = graph(adjacencyMatrix>0);
    %   showAdjacencyGraphs(adjacencyMatrix, G);
    %
    % See also: imagesc, graph, digraph, plot

    arguments
        numMatchesAll (:, :) {mustBeNumeric, mustBeFinite, mustBeNonnegative}
        numMatchesG {mustBeA(numMatchesG, {'graph', 'digraph'})}
    end

    % Basic shape/consistency checks
    N = size(numMatchesAll, 1);

    if size(numMatchesAll, 2) ~= N
        error('showAdjacencyGraphs:SquareMatrix', 'numMatchesAll must be an N-by-N matrix.');
    end

    % Ensure graph has the same number of nodes as the adjacency matrix
    try
        nG = numnodes(numMatchesG);
    catch
        error('showAdjacencyGraphs:InvalidGraph', 'Unable to determine number of nodes in numMatchesG.');
    end

    if nG ~= N
        error('showAdjacencyGraphs:NodeMismatch', 'numMatchesG has %d nodes but numMatchesAll is %d-by-%d.', nG, N, N);
    end

    % Plot adjacency matrix (match counts)
    figure('Name', 'Adjacency matrix');
    imagesc(numMatchesAll);
    axis equal tight;
    colormap jet;
    colorbar;
    title('Match Counts (Adjacency Matrix View)');
    xlabel('Image j');
    ylabel('Image i');

    % Plot graph view
    figure('Name', 'Graph view');
    plot(numMatchesG);
    axis equal tight;
end
