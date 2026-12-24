function writeJPEG(image, file, quality)
    %WRITEJPEG Save a large image as JPEG with several threads.
    %
    % Syntax
    %   writeJPEG(image, file, quality)
    %
    % Description
    %   imwrite uses one thread. This function encodes horizontal strips in
    %   parallel and joins them with restart markers, which are part of the JPEG
    %   standard. The file decodes to the same pixels as a file from imwrite.
    %   Small images, and encoders with an unexpected layout, use imwrite.
    %
    % Inputs
    %   image   - H-by-W-by-3 uint8 image, at most 65500 pixels per side.
    %   file    - File name with extension.
    %   quality - JPEG quality, 0 to 100.
    %
    % Outputs
    %   none (writes a file)
    %
    % See also: cropNsavePanorama, imwrite, backgroundPool

    arguments
        image (:, :, :) uint8
        file (1, :) char
        quality (1, 1) double {mustBeInRange(quality, 0, 100)}
    end

    [H, W, channels] = size(image);
    pool = backgroundPool;

    if H * W < 4e7 || channels ~= 3 || pool.NumWorkers < 2 || ~joinStrips(image, file, quality, pool)
        imwrite(image, file, 'Quality', quality);
    end

end

function done = joinStrips(image, file, quality, pool)
    % JOINSTRIPS Encode strips on several threads and write them as one file.
    %   done = joinStrips(image, file, quality, pool)
    %
    % Inputs:
    %   image, file, quality - see writeJPEG
    %   pool                 - thread pool
    %
    % Outputs:
    %   done - false if the strips cannot be joined; no file is written then

    arguments
        image (:, :, 3) uint8
        file (1, :) char
        quality (1, 1) double
        pool (1, 1)
    end

    done = false;
    [H, W, ~] = size(image);
    unit = 16; % pixels per coding unit with 4:2:0 color
    unitsPerRow = ceil(W / unit);
    % A restart interval has at most 65535 units
    unitRows = min(floor(65535 / unitsPerRow), ceil(H / unit / (2 * pool.NumWorkers)));
    first = 1:unitRows * unit:H;
    jobs = parallel.FevalFuture.empty;

    for k = 1:numel(first)
        rows = first(k):min(first(k) + unitRows * unit - 1, H);
        jobs(k) = parfeval(pool, @encodeStrip, 2, image(rows, :, :), quality);
    end

    [headers, scans] = fetchOutputs(jobs, 'UniformOutput', false);

    % The headers must agree except for the height
    header = headers{1};
    sof = findSegment(header, 192); % baseline frame
    if isempty(sof) || header(sof + 11) ~= 34, return; end % 34: first component sampled 2-by-2

    for k = 1:numel(headers)
        other = headers{k};
        if numel(other) ~= numel(header), return; end
        other(sof + (5:6)) = header(sof + (5:6));
        if ~isequal(other, header), return; end
    end

    header(sof + (5:6)) = [floor(H / 256), mod(H, 256)];
    sos = findSegment(header, 218); % start of the scan
    interval = unitRows * unitsPerRow;
    restart = uint8([255 221 0 4 floor(interval / 256) mod(interval, 256)]);

    id = fopen(file, 'w');
    if id < 0, error('writeJPEG:File', 'Cannot write %s.', file); end
    closeFile = onCleanup(@() fclose(id));
    fwrite(id, [header(1:sos - 1), restart, header(sos:end)]);

    for k = 1:numel(scans)
        fwrite(id, scans{k});
        if k < numel(scans), fwrite(id, uint8([255, 208 + mod(k - 1, 8)])); end
    end

    fwrite(id, uint8([255 217])); % end of the image
    done = true;
end

function [header, scan] = encodeStrip(strip, quality)
    % ENCODESTRIP Encode a strip and split the file into header and data.
    %   [header, scan] = encodeStrip(strip, quality)
    %
    % Inputs:
    %   strip   - h-by-W-by-3 uint8 image
    %   quality - JPEG quality
    %
    % Outputs:
    %   header - bytes up to the end of the scan header (uint8 row vector)
    %   scan   - compressed data without the end marker

    arguments
        strip (:, :, 3) uint8
        quality (1, 1) double
    end

    name = [tempname, '.jpg'];
    removeFile = onCleanup(@() delete(name));
    imwrite(strip, name, 'Quality', quality);
    id = fopen(name, 'r');
    bytes = fread(id, [1 Inf], '*uint8');
    fclose(id);
    sos = findSegment(bytes, 218);
    last = sos + 1 + 256 * double(bytes(sos + 2)) + double(bytes(sos + 3));
    header = bytes(1:last);
    scan = bytes(last + 1:end - 2);
end

function position = findSegment(bytes, marker)
    % FINDSEGMENT Position of a segment in a JPEG header.
    %   position = findSegment(bytes, marker)
    %
    % Inputs:
    %   bytes  - JPEG file or header (uint8 row vector)
    %   marker - second byte of the segment marker
    %
    % Outputs:
    %   position - index of the first marker byte, [] if there is none

    arguments
        bytes (1, :) uint8
        marker (1, 1) double
    end

    position = 3; % after the start marker

    while position + 3 <= numel(bytes) && bytes(position) == 255
        if bytes(position + 1) == marker, return; end
        position = position + 2 + 256 * double(bytes(position + 2)) + double(bytes(position + 3));
    end

    position = [];
end
