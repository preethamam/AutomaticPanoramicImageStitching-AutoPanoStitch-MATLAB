function motion = usedCameraMotion(cameraMotion, isFlat)
    %USEDCAMERAMOTION Camera motion of a panorama, with 'auto' resolved.
    %
    % Syntax
    %   motion = usedCameraMotion(cameraMotion, isFlat)
    %
    % Description
    %   Returns the camera motion that the user chose. For 'auto', returns the
    %   motion that the bundle adjustment detected.
    %
    % Inputs
    %   cameraMotion - input.cameraMotion.
    %   isFlat       - true: the panorama was aligned as a flat scene
    %                  (cameras(1).isPlanar).
    %
    % Outputs
    %   motion - 'rotating' | 'planar' | 'planarSkew' | 'planarPerspective' |
    %            'translation'.
    %
    % See also: displayPanorama, cropNsavePanorama, bundleAdjustmentRKfFast

    arguments
        cameraMotion {mustBeTextScalar}
        isFlat (1, 1) logical
    end

    motion = char(cameraMotion);

    if strcmpi(motion, 'auto')
        motion = 'rotating';
        if isFlat, motion = 'planarPerspective'; end
    end

end
