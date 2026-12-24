function [margin, unit] = pyramidMargin(bands, sigma)
    %PYRAMIDMARGIN Pixels around a tile that can influence its multi-band result.
    %
    % Syntax
    %   [margin, unit] = pyramidMargin(bands, sigma)
    %
    % Inputs
    %   bands - Number of pyramid bands.
    %   sigma - 0: 5-tap binomial filter | otherwise: Gaussian filter, then a
    %           bilinear reduction (see blendTile).
    %
    % Outputs
    %   margin - Margin in pixels.
    %   unit   - Size of one pixel of the coarsest band.
    %
    % See also: blendTile, blendPanorama

    arguments
        bands (1, 1) double {mustBeInteger, mustBePositive}
        sigma (1, 1) double {mustBeNonnegative}
    end

    unit = 2 ^ (bands - 1);
    margin = 4 * unit; % 2 pixels per band going down the pyramid and 2 going up
    if sigma > 0, margin = (2 * ceil(2 * sigma) + 4) * unit; end
end
