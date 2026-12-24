function result = tryGPU(task, useGPU)
    %TRYGPU Run a step on the GPU, or on the CPU if the GPU memory is too small.
    %
    % Syntax
    %   result = tryGPU(task, useGPU)
    %
    % Inputs
    %   task   - Function handle result = task(useGPU).
    %   useGPU - false: use the CPU directly.
    %
    % Outputs
    %   result - Output of the task.
    %
    % See also: isMemoryError, renderPanorama

    arguments
        task (1, 1) function_handle
        useGPU (1, 1) logical
    end

    try
        result = task(useGPU);
    catch ME
        if ~useGPU || ~isMemoryError(ME), rethrow(ME); end
        result = task(false);
    end

end
