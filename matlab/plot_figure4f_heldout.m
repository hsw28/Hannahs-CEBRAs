function result = plot_figure4f_heldout(resultsDir,metric,makeFigure)
%PLOT_FIGURE4F_HELDOUT Plot saved scores from figure4f_heldout_decoding.py.
% Defaults to balanced accuracy. Labels are never used to fit a model here.
if nargin < 1 || isempty(resultsDir)
    resultsDir = '/Users/Hannah/Programming/data_eyeblink/figure4f_heldout_pca_lda_cebra_3d';
end
if isfile(fullfile(resultsDir,'cross_animal_pair_scores.csv'))
    if nargin < 2 || isempty(metric), metric = "accuracy"; end
    if nargin < 3, makeFigure = true; end
    result = plot_figure4f_3coordinates(resultsDir,metric,makeFigure);
    return
end
if nargin < 2 || isempty(metric), metric = "balanced_accuracy"; end
if nargin < 3, makeFigure = true; end
metric = string(metric);
assert(ismember(metric,["accuracy","balanced_accuracy"]),'Unknown decoding metric.');
settings = jsondecode(fileread(fullfile(resultsDir,'settings.json')));
pairPath = fullfile(resultsDir,'pair_scores.csv');
opts = detectImportOptions(pairPath,'TextType','string');
opts = setvartype(opts,{'train_rat','test_rat'},'string');
pairs = readtable(pairPath,opts);
bars = readtable(fullfile(resultsDir,'bar_stats.csv'),'TextType','string');
contrasts = readtable(fullfile(resultsDir,'contrasts.csv'),'TextType','string');
result.settings = settings;
result.pairScores = pairs;
result.barStats = bars(bars.metric==metric,:);
result.contrasts = contrasts(contrasts.metric==metric,:);
ratIDs = string(settings.rat_ids);
comparisons = ["A_to_A","A_to_B","B_to_B"];
comparisonNames = ["A(n) to A(n)","A(n) to B(1)","B(1) to B(1)"];
conditions = ["actual","source_label_shuffle"];
groupNames = ["Across-rat actual","Across-rat shuffle","Within-rat actual"];
metricLabel = strrep(metric,'_',' ');
chance = 1/5; % CSUS5 with two held-out samples per class per trial.
n = numel(ratIDs);
result.matrices = nan(n,n,numel(comparisons),numel(conditions));
for k = 1:numel(comparisons)
    for c = 1:numel(conditions)
        S = pairs(pairs.comparison==comparisons(k) & pairs.condition==conditions(c),:);
        [knownTest,i] = ismember(S.test_rat,ratIDs);
        [knownTrain,j] = ismember(S.train_rat,ratIDs);
        assert(all(knownTest & knownTrain),'Unrecognized rat ID in %s',pairPath);
        ix = sub2ind([n n],i,j);
        assert(numel(unique(ix))==n*n && height(S)==n*n,'Incomplete decoding matrix in %s',pairPath);
        M = nan(n);
        M(ix) = S.(metric);
        result.matrices(:,:,k,c) = M;
    end
end
fprintf('\nFIGURE 4f   Fully held-out %s | CSUS5, %d latents\n',metricLabel,settings.dimension);
fprintf('Decoder %s, %d CEBRA runs, %d whole-trial folds and %d source-label shuffles per run/fold.\n', ...
    settings.decoder,settings.runs,settings.folds,settings.shuffles);
disp(result.barStats);
fprintf('Differences, 95%% CIs, and unadjusted approximate two-sided P values (rat jackknife).\n');
C = result.contrasts;
for k = 1:height(C)
    fprintf('%s  %s minus %s: %+.3f pp [%+.3f, %+.3f], P = %.15g\n',C.comparison(k), ...
        C.first(k),C.second(k),100*C.difference(k),100*C.ci_low(k),100*C.ci_high(k),C.p_unadjusted(k));
end
if ~makeFigure, return; end

result.figure = figure('Color','w','Name','Figure 4f | Held-out decoding','Position',[80 80 1040 850]);
layout = tiledlayout(result.figure,numel(comparisons),3,'TileSpacing','compact');
% Viridis anchors reproduce the reference's purple-to-yellow palette.
anchors = [68 1 84; 72 35 116; 64 67 135; 52 94 141; 41 120 142; ...
    32 144 140; 34 167 132; 68 190 112; 121 209 81; 189 222 38; 253 231 37]/255;
heatmapColors = interp1(linspace(0,1,size(anchors,1)),anchors,linspace(0,1,256),'pchip');
barColors = [62 95 165; 157 165 178; 20 147 105]/255;
colorMax = max(result.matrices(:));
colorMin = min(chance,colorMax-eps(colorMax));
colorTicks = linspace(colorMin,colorMax,5);
for k = 1:numel(comparisons)
    for c = 1:numel(conditions)
        ax = nexttile(layout);
        M = result.matrices(:,:,k,c);
        imagesc(ax,M,[colorMin colorMax]);
        axis(ax,'image'); hold(ax,'on');
        colormap(ax,heatmapColors);
        set(ax,'XTick',1:n,'YTick',1:n,'XTickLabel',ratIDs,'YTickLabel',ratIDs);
        xlabel(ax,'Train rat'); ylabel(ax,'Test rat');
        for i = 1:n
            rectangle(ax,'Position',[i-.5 i-.5 1 1],'EdgeColor','k');
            for j = 1:n
                level = min(1,max(0,(M(i,j)-colorMin)/(colorMax-colorMin)));
                colorIndex = min(256,1+floor(256*level));
                rgb = heatmapColors(colorIndex,:);
                color = 'k';
                if dot(rgb,[.2126 .7152 .0722])<.55, color = 'w'; end
                text(ax,j,i,sprintf('%.2f',M(i,j)),'Color',color,'HorizontalAlignment','center');
            end
        end
        if c==1
            title(ax,comparisonNames(k)+" | Actual");
        else
            title(ax,comparisonNames(k)+" | Source-label shuffle");
            cb = colorbar(ax); cb.Label.String = metricLabel;
            cb.Ticks = unique(colorTicks);
        end
    end
    ax = nexttile(layout);
    S = result.barStats(result.barStats.comparison==comparisons(k),:);
    [found,order] = ismember(groupNames,S.group);
    assert(all(found),'Missing summary groups for %s',comparisons(k));
    S = S(order,:);
    h = bar(ax,S.mean,'FaceColor','flat'); hold(ax,'on');
    h.CData = barColors;
    errorbar(ax,1:3,S.mean,S.jackknife_se,'k.','LineWidth',1);
    yline(ax,chance,'--','Color',[.4 .4 .4]);
    ylim(ax,[0 max(1,1.05*max(S.mean+S.jackknife_se))]);
    set(ax,'XTick',1:3,'XTickLabel',groupNames);
    xtickangle(ax,20);
    ylabel(ax,metricLabel); title(ax,'Mean \pm rat jackknife SE','Interpreter','tex');
end
title(layout,'f   Held-out CSUS5 decoding with target calibration');
end
