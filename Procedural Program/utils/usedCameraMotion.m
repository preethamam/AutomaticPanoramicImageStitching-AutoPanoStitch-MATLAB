function motion = usedCameraMotion(cameraMotion, cameras)
    %USEDCAMERAMOTION Camera motion of a panorama, with 'auto' resolved.
    %
    % Syntax
    %   motion = usedCameraMotion(cameraMotion, cameras)
    %
    % Description
    %   Returns the camera motion that the user chose. For 'auto', returns the
    %   motion that the bundle adjustment detected.
    %
    % Inputs
    %   cameraMotion - input.cameraMotion.
    %   cameras      - Camera struct array of the panorama. Reads isPlanar and,
    %                  for flat scenes, flatMotion of the first camera.
    %
    % Outputs
    %   motion - 'rotating' | 'planar' | 'planarSkew' | 'planarPerspective' |
    %            'translation'.
    %
    % See also: displayPanorama, cropNsavePanorama, bundleAdjustmentRKfFast

    arguments
        cameraMotion {mustBeTextScalar}
        cameras (1, :) struct {mustBeNonempty}
    end

    motion = char(cameraMotion);

    if strcmpi(motion, 'auto')
        motion = 'rotating';
        if cameras(1).isPlanar, motion = cameras(1).flatMotion; end
    end

end
