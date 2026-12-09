%% Held-out task versus ordered non-task controls
% Imports heldout_task_nontask_summary.csv from each rat directory,
% averages the two consistency directions, performs paired tests across rats,
% and displays (without saving) a paired comparison figure.

clear; clc;

%% Configuration
dataRoot = '/Users/Hannah/Programming/data_eyeblink';
rats = {'0222','0307','0313','0816','314'};

% Use the folder names exactly as they appear on disk.
ratFolders = {'0222','0307','0313','0816','314'};
resultFolder = 'nontask_heldout_MIT_ordered50';
summaryName = 'heldout_task_nontask_summary.csv';

%% Import and extract bidirectional values
taskConsistency = nan(numel(rats),1);
nonTaskConsistency = nan(numel(rats),1);
taskDecoding = nan(numel(rats),1);
nonTaskDecoding = nan(numel(rats),1);

for i = 1:numel(rats)
    csvPath = fullfile(dataRoot, ['rat' ratFolders{i}], 'cebra_variables', ...
        resultFolder, summaryName);
    if ~isfile(csvPath)
        error('Missing summary CSV: %s', csvPath);
    end

    T = readtable(csvPath);

    taskConsistency(i) = bidirectionalMean(T, 'task_An', 'task_B1', 'mean');
    nonTaskConsistency(i) = bidirectionalMean(T, 'nontask_An', 'nontask_B1', 'mean');

    % Secondary measure: held-out decoder accuracy, averaged across directions.
    taskDecoding(i) = bidirectionalMean(T, 'task_An', 'task_B1', ...
        'decoding_mean', 'decoder');
    nonTaskDecoding(i) = bidirectionalMean(T, 'nontask_An', 'nontask_B1', ...
        'decoding_mean', 'decoder');
end

results = table(string(rats(:)), taskConsistency, nonTaskConsistency, ...
    taskDecoding, nonTaskDecoding, ...
    'VariableNames', {'Rat','TaskConsistency','NonTaskConsistency', ...
    'TaskDecoding','NonTaskDecoding'});
disp(results);

%% Primary paired statistical test: consistency across rats
consistencyDifference = taskConsistency - nonTaskConsistency;
[hConsistency, pConsistency, ciConsistency, statsConsistency] = ...
    ttest(taskConsistency, nonTaskConsistency);
dzConsistency = mean(consistencyDifference) / std(consistencyDifference);
pExactConsistency = exactPairedSignP(consistencyDifference);

fprintf('\nPRIMARY: held-out consistency, task minus ordered non-task\n');
fprintf('Task mean = %.4f; ordered non-task mean = %.4f\n', ...
    mean(taskConsistency), mean(nonTaskConsistency));
fprintf('Paired t-test: t(%d) = %.4f, p = %.6g\n', ...
    statsConsistency.df, statsConsistency.tstat, pConsistency);
fprintf('95%% CI for mean difference: [%.4f, %.4f]\n', ...
    ciConsistency(1), ciConsistency(2));
fprintf('Cohen''s dz = %.4f; exact paired sign permutation p = %.6g\n', ...
    dzConsistency, pExactConsistency);

%% Secondary paired statistical test: decoding
decodingDifference = taskDecoding - nonTaskDecoding;
[~, pDecoding, ciDecoding, statsDecoding] = ...
    ttest(taskDecoding, nonTaskDecoding);
fprintf('\nSECONDARY: held-out decoding accuracy\n');
fprintf('Task mean = %.4f; ordered non-task mean = %.4f\n', ...
    mean(taskDecoding), mean(nonTaskDecoding));
fprintf('Paired t-test: t(%d) = %.4f, p = %.6g\n', ...
    statsDecoding.df, statsDecoding.tstat, pDecoding);
fprintf('95%% CI for mean difference: [%.4f, %.4f]\n', ...
    ciDecoding(1), ciDecoding(2));

%% Display figure; nothing is written to disk
figure('Color','w','Name','Held-out task versus ordered non-task');
tiledlayout(1,2,'TileSpacing','compact','Padding','compact');

nexttile;
plotPaired(taskConsistency, nonTaskConsistency, ...
    'Held-out consistency', [0.16 0.32 0.62], [0.75 0.35 0.12]);
title(sprintf('Consistency (paired p = %.3g)', pConsistency));

nexttile;
plotPaired(taskDecoding, nonTaskDecoding, ...
    'Held-out decoding accuracy', [0.16 0.32 0.62], [0.75 0.35 0.12]);
yline(0.2,'--','5-class chance','Color',[0.35 0.35 0.35], ...
    'LabelHorizontalAlignment','left');
title(sprintf('Decoder (paired p = %.3g)', pDecoding));

sgtitle('Task versus ordered non-task: held-out evaluation');

%% Local helper functions
function value = bidirectionalMean(T, sourceName, targetName, fieldName, directionName)
    if nargin < 5
        directionName = 'source_to_target';
    end
    mask1 = strcmp(string(T.source), sourceName) & ...
        strcmp(string(T.target), targetName) & ...
        strcmp(string(T.direction), directionName);
    mask2 = strcmp(string(T.source), targetName) & ...
        strcmp(string(T.target), sourceName) & ...
        strcmp(string(T.direction), directionName);
    if nnz(mask1) ~= 1 || nnz(mask2) ~= 1
        error('Expected exactly two directional rows for %s versus %s.', ...
            sourceName, targetName);
    end
    values = [T.(fieldName)(mask1); T.(fieldName)(mask2)];
    if any(isnan(values))
        error('Missing %s value for %s versus %s.', fieldName, sourceName, targetName);
    end
    value = mean(values);
end

function p = exactPairedSignP(d)
    % Two-sided exact sign-flip test across the five rats.
    d = d(isfinite(d));
    n = numel(d);
    observed = abs(mean(d));
    signs = dec2bin(0:(2^n-1)) - '0';
    signs(signs == 0) = -1;
    nullMeans = abs(mean(signs .* d(:)', 2));
    p = (1 + nnz(nullMeans >= observed)) / (1 + numel(nullMeans));
end

function plotPaired(a, b, yLabelText, colorA, colorB)
    hold on;
    n = numel(a);
    x = [1 2];
    for k = 1:n
        plot(x, [a(k) b(k)], '-o', 'Color',[0.65 0.65 0.65], ...
            'MarkerFaceColor',[0.65 0.65 0.65], 'LineWidth',1);
    end
    errorbar(1, mean(a), std(a)/sqrt(n), 'o', 'Color',colorA, ...
        'MarkerFaceColor',colorA, 'LineWidth',2, 'CapSize',10);
    errorbar(2, mean(b), std(b)/sqrt(n), 'o', 'Color',colorB, ...
        'MarkerFaceColor',colorB, 'LineWidth',2, 'CapSize',10);
    xlim([0.7 2.3]);
    xticks(x); xticklabels({'Task A(n)–B1','Ordered non-task A(n)–B1'});
    ylabel(yLabelText);
    grid on; box off;
end
