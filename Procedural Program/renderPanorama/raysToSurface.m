function [a, b] = raysToSurface(rays, surface, limit)
    %RAYSTOSURFACE Position of viewing rays on the projection surface.
    %
    % Syntax
    %   [a, b] = raysToSurface(rays, surface)
    %   [a, b] = raysToSurface(rays, surface, limit)
    %
    % Description
    %   Reverse of the formulas in warpToCanvas (canvasRays). With t the azimuth,
    %   p the latitude and c the angle to the view direction:
    %
    %     'sphere'         a = t             b = p
    %     'cylinder'       a = t             b = tan(p)
    %     'mercator'       a = t             b = asinh(tan(p))
    %     'vedutismo'      a = 2*tan(t/2)    b = 2*tan(p)/(1 + cos(t))
    %     'plane', 'flat'  distance from the center tan(c)
    %     'stereographic'  distance from the center tan(c/2)
    %     'fisheye'        distance from the center c
    %     'orthographic'   distance from the center sin(c)
    %
    % Inputs
    %   rays    - 3-by-P directions, y pointing down.
    %   surface - Surface name, see above.
    %   limit   - Largest distance from the center that is shown (default Inf);
    %             'fisheye' only.
    %
    % Outputs
    %   a, b - 1-by-P coordinates, NaN where the surface does not show the ray.
    %
    % See also: warpToCanvas, panoramaCanvas, annotatePanorama

    arguments
        rays (3, :) double
        surface (1, :) char
        limit (1, 1) double {mustBePositive} = Inf
    end

    x = rays(1, :); y = rays(2, :); z = rays(3, :);
    level = hypot(x, z); % length in the horizontal plane

    switch surface
        case 'sphere'
            a = atan2(x, z); b = atan2(y, level);
        case 'cylinder'
            a = atan2(x, z); b = y ./ level;
        case 'mercator'
            a = atan2(x, z); b = asinh(y ./ level);
        case 'vedutismo'
            depth = (level + z) / 2;
            depth(depth <= 1e-3 * level) = NaN; % straight behind the viewer
            a = x ./ depth; b = y ./ depth;
        case {'fisheye', 'orthographic'}
            off = hypot(x, y);

            if strcmp(surface, 'fisheye')
                distance = atan2(off, z);
                distance(distance > limit) = NaN;
            else
                distance = off ./ hypot(off, z);
                distance(z < 0) = NaN; % far side of the globe
            end

            scale = distance ./ max(off, realmin);
            a = x .* scale; b = y .* scale;
        case {'plane', 'flat', 'stereographic'}
            if strcmp(surface, 'stereographic'), z = z + sqrt(sum(rays .^ 2, 1)); end
            z(z <= 0) = NaN; % behind the plane
            a = x ./ z; b = y ./ z;
        otherwise
            error('raysToSurface:Surface', 'Unknown canvas surface: %s', surface);
    end

end
