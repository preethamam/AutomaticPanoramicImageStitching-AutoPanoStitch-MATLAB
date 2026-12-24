function tf = isMemoryError(ME)
    %ISMEMORYERROR True if an error means that the GPU memory was too small.
    %
    % Syntax
    %   tf = isMemoryError(ME)
    %
    % Inputs
    %   ME - MException object.
    %
    % Outputs
    %   tf - Logical scalar.
    %
    % See also: tryGPU, blendPanorama

    arguments
        ME (1, 1) MException
    end

    tf = contains([ME.identifier ' ' ME.message], {'OOM', 'memory'}, 'IgnoreCase', true);
end
