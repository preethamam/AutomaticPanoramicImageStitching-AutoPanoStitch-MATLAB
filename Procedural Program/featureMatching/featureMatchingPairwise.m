function matches = featureMatchingPairwise(input, allDescriptors, numImg)
    %FEATUREMATCHINGPAIRWISE Pairwise feature matching across images using upper-triangular schedule.
    %
    % Syntax
    %   matches = featureMatchingPairwise(input, allDescriptors, numImg)
    %
    % Description
    %   Builds a numImg-by-numImg cell array of pairwise feature matches. The
    %   function computes matches only for the upper-triangular (i<j) pairs using
    %   a parallel loop and leaves the diagonal and lower triangle empty. Matching
    %   is delegated to getMatches, which can use MATLAB's matchFeatures or a
    %   custom matcher depending on flags in input.
    %
    % Inputs
    %   input          - Struct of matching parameters. Expected fields include:
    %                    • useMATLABFeatureMatch (logical/0-1)
    %                    • Matchingmethod ('Approximate'|'Exhaustive')
    %                    • Matchingthreshold (scalar)
    %                    • Ratiothreshold (scalar)
    %                    • ApproxFloatNNMethod, used by matchFeaturesScratch
    %   allDescriptors - 1-by-numImg cell array; each cell contains descriptors for one image
    %                    compatible with the chosen matching method.
    %   numImg         - Number of images (defines the size of the output cell matrix).
    %
    % Output
    %   matches        - numImg-by-numImg cell array. For i<j, matches{i,j} is a K-by-2
    %                    array of matched indices [idxInImageI idxInImageJ]. Other cells
    %                    remain empty.
    %
    % Notes
    %   - Uses parfor to parallelize pair matching over the upper-triangular index set.
    %   - The function does not mirror matches to the lower triangle; consumers should
    %     access only the upper triangle or symmetrize as needed.
    %
    % See also: matchFeatures, matchFeaturesScratch, ind2sub, triu, parfor

    arguments
        input struct
        allDescriptors cell
        numImg (1, 1) {mustBeNumeric, mustBeFinite, mustBePositive}
    end

    % Initialize
    matches = cell(numImg);
    matSize = size(matches);

    % Use symmetry and run for upper triangular matrix
    IuppeIdx = nonzeros(triu(reshape(1:numel(matches), size(matches)), 1));

    % Initialize
    matches_ij = cell(1, length(IuppeIdx));

    % Match features
    parfor i = 1:length(IuppeIdx)
        % IND2SUB converts from a "linear" index into individual
        % subscripts
        [ii, jj] = ind2sub(matSize, IuppeIdx(i));
        matches_ij{i} = getMatches(input, allDescriptors{ii}, allDescriptors{jj});
    end

    % Populate the upper triangle
    matches(IuppeIdx) = matches_ij;
end

%--------------------------------------------------------------------------------------------------------
% Auxiliary functions
%--------------------------------------------------------------------------------------------------------
function matches = getMatches(input, features1, features2)
    %GETMATCHES Match descriptors between two images.
    %
    % Syntax
    %   matches = getMatches(input, features1, features2)
    %
    % Description
    %   Matches descriptors from features1 to features2 using either MATLAB's
    %   matchFeatures or a custom implementation (matchFeaturesScratch) based on
    %   input.useMATLABFeatureMatch. Returns index pairs as a K-by-2 array.
    %
    % Inputs
    %   input     - Struct of matching options. Common fields:
    %               • useMATLABFeatureMatch (logical)
    %               • Matchingmethod, Matchingthreshold, Ratiothreshold
    %               • ApproxFloatNNMethod, used by matchFeaturesScratch
    %   features1 - Descriptors from image 1 (format compatible with selected matcher).
    %   features2 - Descriptors from image 2.
    %
    % Output
    %   matches   - K-by-2 double array of matched descriptor indices [idx1 idx2].
    %
    % Notes
    %   - Enforces unique matches (one-to-one) via Unique=true.
    %   - MaxRatio applies Lowe's ratio test in both matchers.

    arguments
        input struct
        features1 {mustBeA(features1, {'numeric', 'logical', 'binaryFeatures'})}
        features2 {mustBeA(features2, {'numeric', 'logical', 'binaryFeatures'})}
    end

    if input.useMATLABFeatureMatch == 1
        matches = matchFeatures(features1, features2, 'Method', input.Matchingmethod, ...
            'MatchThreshold', input.Matchingthreshold, ...
            'MaxRatio', input.Ratiothreshold, Unique = true);
    else
        [matches, ~] = matchFeaturesScratch(features1, features2, ...
            'Method', input.Matchingmethod, ...
            'ApproxFloatNNMethod', input.ApproxFloatNNMethod, ...
            'MatchThreshold', input.Matchingthreshold, ... % SSD threshold
            'MaxRatio', input.Ratiothreshold, ...
            'Unique', true, ...
            'ApproxKDBucketSize', 40);
    end

    matches = double(matches);
end
