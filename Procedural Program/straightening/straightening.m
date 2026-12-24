function straightenedTforms = straightening(input, ccbundlerTforms)
    % STRAIGHTENING Align camera rotations so the panorama appears upright.
    %   straightenedTforms = straightening(input, ccbundlerTforms) computes a
    %   single global rotation per connected component of cameras/images so that
    %   the resulting panorama is visually upright. For each component, it derives
    %   an "up" direction from the distribution of camera X-axes and rotates
    %   all cameras in that component by the same world-frame transform.
    %
    %   Input
    %   - input: struct with fields:
    %         straightenPanoramas    - false returns the cameras unchanged.
    %         straighteningUpangleT  - [t1 t2 t3] limits in degrees of the angle
    %                                  between "up" and the world Y-axis.
    %         straighteningThetaT    - limit in degrees of the global rotation.
    %   - ccbundlerTforms: 1-by-K or K-by-1 cell array. Each cell is empty or
    %       contains a struct array of cameras with fields:
    %         R        - 3x3 numeric rotation matrix (world -> camera).
    %         isPlanar - true for flat scenes, which are returned unchanged.
    %
    %   Output
    %   - straightenedTforms: 1-by-K cell array with the updated R fields; []
    %       if ccbundlerTforms is empty or not a vector.
    %
    %   Method (high-level)
    %   - For each component, collect each camera's X-axis in world coords
    %     (row 1 of R). Find the least-variation direction via SVD; treat this
    %     as "up". Average Z-axes to get a dominant horizontal direction, then
    %     build an orthonormal world basis S = [x up z] and replace the rotation
    %     R of every camera in that component by R*S.
    %   - "up" is the Y-axis of the straightened world. It points the same way as
    %     the camera Y-axes, which is down in the images.
    %   - Vertical sweeps (X-axes nearly constant, Y-axes fanned out) have no
    %     well-defined least-variation direction. For these, "up" comes from
    %     the mean Y-axis made orthogonal to the mean X-axis, which levels the
    %     average roll and centers the pitch.
    %
    %   Notes
    %   - If the component is degenerate (e.g., averaged Z-axis is parallel to
    %     the computed up direction), a robust fallback is used to avoid
    %     zero-norm cross products; if this also fails, the identity transform
    %     is applied for that component.
    %   - The cameras are left unchanged when the up-angle lies between t1 and
    %     t3, or when it exceeds t2 and the rotation exceeds straighteningThetaT.
    %
    %   See also recognizePanoramas, svd, cross

    arguments
        input (1, 1) struct 
        ccbundlerTforms cell
    end

    % Validate cell shape and contents
    if ~(isvector(ccbundlerTforms) && ~isempty(ccbundlerTforms))
        try 
            error('straightening:InvalidInput', 'ccbundlerTforms must be a nonempty vector cell array.');
        catch
            straightenedTforms = [];
            return
        end
    end

    for cc = 1:numel(ccbundlerTforms)

        % Check for empty camera
        if isempty(ccbundlerTforms{cc}), continue, end

        cams = ccbundlerTforms{cc};

        if ~(isstruct(cams) && ~isempty(cams) && isfield(cams, 'R'))
            error('straightening:InvalidCellContent', 'Each cell must contain a nonempty struct array with field R.');
        end

        for k = 1:numel(cams)
            Rk = cams(k).R;

            if ~(isnumeric(Rk) && isequal(size(Rk), [3, 3]) && all(isfinite(Rk(:))))
                error('straightening:InvalidRotation', 'R must be a 3x3 finite numeric matrix.');
            end

        end

    end

    % Initialize output
    straightenedTforms = cell(1, numel(ccbundlerTforms));

    parfor cc = 1:numel(ccbundlerTforms)

        if isempty(ccbundlerTforms{cc}), continue, end

        cams = ccbundlerTforms{cc};

        % Flat scenes have no rotation to straighten
        if cams(1).isPlanar || ~input.straightenPanoramas
            % Keep the cameras as they are
            straightenedTforms{cc} = cams;
            continue, 
        end

        % Collect each camera's X-axis in WORLD coords (R: world->cam ⇒ row 1)
        X = cell2mat(arrayfun(@(c) c.R(1, 1:3)', cams, 'UniformOutput', false));
        C = X * X.'; % sum_i X_i X_i^T
        [~, ~, V] = svd(C);
        up = V(:, end); % "up" direction (smallest singular)

        % The SVD leaves the sign of "up" open. It becomes the world Y-axis, so
        % it must point the same way as the average camera Y-axis (down in the
        % images)
        Yaxes = cell2mat(arrayfun(@(c) c.R(2, 1:3)', cams, 'UniformOutput', false));
        avgY = mean(Yaxes, 2);
        avgY = avgY / norm(avgY);

        if dot(up, avgY) < 0
            % Opposite to the camera Y-axes: flip it
            up = -up;
        end

        % Average Z (world)
        Zsum = sum(cell2mat(arrayfun(@(c) c.R(3, :)', cams, 'UniformOutput', false)), 2);

        % Vertical sweep: the cameras pitch about their shared X-axis, so the
        % X-axes barely vary while the Y-axes fan out. The SVD "up" is then set
        % by noise, so build the frame from the mean X- and Y-axes instead. A
        % yaw sweep always spreads X at least as much as Y, so horizontal
        % panoramas never enter this branch.
        sX = svd(C);
        sY = svd(Yaxes * Yaxes.');
        meanX = mean(X, 2);
        sweepType = 'horizontal'; % log label; also covers grids and full loops

        if sX(2) < 0.1 * sY(2) && norm(mean(Yaxes, 2)) > 0.1 && norm(meanX) > 0.1
            meanX = meanX / norm(meanX);
            upSweep = avgY - dot(avgY, meanX) * meanX;

            if norm(upSweep) > 0.1
                up = upSweep / norm(upSweep);
                Zsum = cross(meanX, up); % gives xhat = meanX below
                sweepType = 'vertical';
            end
        end

        % Build an orthonormal frame with Y = up
        xhat = cross(up, Zsum);

        if norm(xhat) < eps
            % Choose an auxiliary axis not parallel to up
            e1 = [1; 0; 0];

            if abs(dot(up, e1)) > 0.99
                e1 = [0; 0; 1];
            end

            xhat = cross(up, e1);
        end

        if norm(xhat) < eps
            % Degenerate case — fall back to identity transform
            S = eye(3);
        else
            xhat = xhat / norm(xhat);
            zhat = cross(xhat, up);

            if norm(zhat) < eps
                S = eye(3);
            else
                zhat = zhat / norm(zhat);
                % World basis whose Y is "up"
                B = [xhat, up, zhat];
                % R * B gives the rotations relative to this basis
                S = B; % global rotation we want
            end

        end

        % Check if straightening is necessary
        %----------------------------------------------------------------------------------
        % Compute rotation angle of S using trace
        thetaRad = acos(max(-1, min(1, (trace(S) - 1) / 2)));
        thetaDeg = rad2deg(thetaRad);
        
        % Check the up direction orientation
        upDotWorldUp = abs(dot(up, [0; 1; 0]));
        upAngleDeg = rad2deg(acos(max(-1, min(1, upDotWorldUp))));
                       
        % Decision logic based primarily on up-angle
        if upAngleDeg > input.straighteningUpangleT(1) && upAngleDeg < input.straighteningUpangleT(3)
            % Computed "up" is nearly horizontal - intentional vertical/horizontal pano
            fprintf('Connected Component %d: Skipping %s panorama straightening (rotation=%.1f°, up-angle=%.1f°)\n', cc, sweepType, thetaDeg, upAngleDeg);
            straightenedTforms{cc} = cams;
            continue;
        elseif upAngleDeg > input.straighteningUpangleT(2) && thetaDeg > input.straighteningThetaT
            % Both metrics suggest extreme distortion
            fprintf('Connected Component %d: Skipping %s panorama straightening, extreme distortion (rotation=%.1f°, up-angle=%.1f°)\n', cc, sweepType, thetaDeg, upAngleDeg);
            straightenedTforms{cc} = cams;
            continue;
        end
        
        % Print Applying straightening prompt
        fprintf('Connected Component %d: Applying %s panorama straightening (rotation=%.1f°, up-angle=%.1f°)\n', ...
            cc, sweepType, thetaDeg, upAngleDeg);

        % Apply the *same* world-frame change to every camera
        for k = 1:numel(cams)
            cams(k).R = cams(k).R * S;
        end

        % Store straightened cameras/images
        straightenedTforms{cc} = cams;
    end
end