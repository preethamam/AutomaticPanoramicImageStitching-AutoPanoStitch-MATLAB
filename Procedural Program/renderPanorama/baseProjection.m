function base = baseProjection(name)
    %BASEPROJECTION Projection that a second name stands for.
    %
    % Syntax
    %   base = baseProjection(name)
    %
    % Description
    %   Some names of other programs describe a projection seen in a fixed frame.
    %   Every canvas ends at the outermost image pixels here, so they give the same
    %   picture as the projection itself.
    %
    % Inputs
    %   name - One of projectionNames, or any other projection name.
    %
    % Outputs
    %   base - Name that panoramaCanvas draws; the same as name if it is not a
    %          second name.
    %
    % See also: projectionNames, renderPanorama, displayPanorama

    arguments
        name {mustBeTextScalar}
    end

    switch lower(char(name))
        case {'equirectangular', 'fullsphere'}, base = 'spherical';
        case 'circularfisheye', base = 'fisheye';
        case 'littleplanet', base = 'stereographicDown';
        case 'cubeface', base = 'planar';
        otherwise, base = char(name);
    end

end
