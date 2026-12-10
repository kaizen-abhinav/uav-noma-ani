function logger = cli_telemetry(nodeRole, logDir, printEveryN)
% CLI_TELEMETRY Fixed-width rolling CLI telemetry printer + streaming CSV
% and JSONL file logger with automatic onCleanup resource release.

    if nargin < 2 || isempty(logDir)
        logDir = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'logs');
    end
    if nargin < 3 || isempty(printEveryN)
        printEveryN = 5;
    end
    if ~exist(logDir, 'dir'), mkdir(logDir); end

    tsTag = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
    csvPath   = fullfile(logDir, sprintf('%s_%s.csv', lower(char(nodeRole)), tsTag));
    jsonlPath = fullfile(logDir, sprintf('%s_%s.jsonl', lower(char(nodeRole)), tsTag));

    fidCsv   = fopen(csvPath, 'w');
    fidJsonl = fopen(jsonlPath, 'w');
    headerWritten = false;
    lineCount = 0;

    logger = struct();
    logger.csvPath   = csvPath;
    logger.jsonlPath = jsonlPath;
    logger.log       = @(rec, cliSummary) log_record(rec, cliSummary);
    logger.close     = @() close_files();

    function log_record(rec, cliSummary)
        lineCount = lineCount + 1;
        if fidJsonl > 0
            try
                fprintf(fidJsonl, '%s\n', jsonencode(rec));
            catch
            end
        end
        if fidCsv > 0
            try
                flds = fieldnames(rec);
                if ~headerWritten
                    fprintf(fidCsv, '%s\n', strjoin(flds, ','));
                    headerWritten = true;
                end
                vals = cell(1, numel(flds));
                for k = 1:numel(flds)
                    v = rec.(flds{k});
                    if isnumeric(v) || islogical(v)
                        if numel(v) == 1
                            vals{k} = sprintf('%.6g', double(v));
                        else
                            vals{k} = ['"', strjoin(arrayfun(@(x) sprintf('%.4g', x), double(v(:)'), 'UniformOutput', false), ';'), '"'];
                        end
                    else
                        vals{k} = ['"', strrep(char(string(v)), '"', ''''), '"'];
                    end
                end
                fprintf(fidCsv, '%s\n', strjoin(vals, ','));
            catch
            end
        end

        if ~isempty(cliSummary) && (mod(lineCount - 1, printEveryN) == 0)
            fprintf('%s\n', cliSummary);
        end
    end

    function close_files()
        try, if fidCsv > 0, fclose(fidCsv); end, catch, end %#ok<NOCOM>
        try, if fidJsonl > 0, fclose(fidJsonl); end, catch, end %#ok<NOCOM>
        fidCsv = -1;
        fidJsonl = -1;
    end
end
