function result = plot_figure4f_3coordinates(resultsDir,metric,makeFigure)
% Plot saved 3-coordinate Figure 4f scores. No models are fitted.
if nargin < 2 || isempty(metric), metric = "accuracy"; end
if nargin < 3, makeFigure = true; end
assert(ismember(string(metric),["accuracy","balanced_accuracy"]),'Unknown metric.');
% The saved accuracy equals balanced accuracy for the balanced CSUS5 trials.
settings = jsondecode(fileread(fullfile(resultsDir,'settings.json')));
assert(settings.dimension==3 && strcmp(settings.scheme,'CSUS5'),'Expected 3D CSUS5 scores.');
parts = cell(2,1);
for k = 1:2
    names = ["cross_animal","within_animal"];
    path = fullfile(resultsDir,names(k)+"_pair_scores.csv");
    opts = detectImportOptions(path,'TextType','string');
    opts = setvartype(opts,{'train_rat','test_rat'},'string');
    parts{k} = readtable(path,opts);
end
pairs = vertcat(parts{:});
bars = readtable(fullfile(resultsDir,'mean_sem.csv'),'TextType','string');
contrasts = readtable(fullfile(resultsDir,'caption_contrasts.csv'),'TextType','string');
rats = sort(unique([pairs.train_rat; pairs.test_rat]));
assert(numel(rats)==5,'Expected five rats.');
comparisons = ["A_to_A","A_to_B","B_to_B"];
labels = ["A(n) to A(n)","A(n) to B(1)","B(1) to B(1)"];
conditions = ["actual","source_label_shuffle"];
result.settings = settings;
result.pairScores = pairs;
result.barStats = bars;
result.contrasts = contrasts;
result.ratIDs = rats;
result.matrices = nan(5,5,3,2);
for k = 1:3
    for c = 1:2
        S = pairs(pairs.comparison==comparisons(k) & pairs.condition==conditions(c) & pairs.method=="CEBRA",:);
        [a,i] = ismember(S.test_rat,rats);
        [b,j] = ismember(S.train_rat,rats);
        assert(height(S)==25 && all(a & b),'Incomplete rat matrix.');
        ix = sub2ind([5 5],i,j);
        assert(numel(unique(ix))==25,'Duplicate rat pairs.');
        M = nan(5);
        M(ix) = S.accuracy;
        result.matrices(:,:,k,c) = M;
    end
end
disp(contrasts(contrasts.method=="CEBRA",:));
if ~makeFigure, return; end
result.figure = figure('Color','w','Name','Figure 4f | 3 coordinates','Position',[80 80 1040 850]);
layout = tiledlayout(result.figure,3,3,'TileSpacing','compact');
anchors = [68 1 84;72 35 116;65 68 135;46 94 141;33 145 140;40 174 128;121 209 81;253 231 37]/255;
colors = interp1(linspace(0,1,size(anchors,1)),anchors,linspace(0,1,256),'pchip');
% Shared color limits. Values above .75 saturate in color.
limits = [.2 .75];
for k = 1:3
    for c = 1:2
        ax = nexttile(layout);
        M = result.matrices(:,:,k,c);
        imagesc(ax,M,limits); axis(ax,'image'); hold(ax,'on'); colormap(ax,colors);
        set(ax,'XTick',1:5,'YTick',1:5,'XTickLabel',rats,'YTickLabel',rats);
        xlabel(ax,'Train rat'); ylabel(ax,'Test rat');
        for i = 1:5
            rectangle(ax,'Position',[i-.5 i-.5 1 1],'EdgeColor','k');
            for j = 1:5
                color = 'k';
                if M(i,j) < .36, color = 'w'; end
                text(ax,j,i,sprintf('%.2f',M(i,j)),'Color',color,'HorizontalAlignment','center');
            end
        end
        title(ax,labels(k)+" | "+conditions(c),'Interpreter','none');
    if c==2
        cb=colorbar(ax); cb.Label.String='Accuracy'; cb.Ticks=[.2:.1:.7 .75];
    end
    end
    ax = nexttile(layout);
    groups = ["cross_animal","cross_animal","within_animal"];
    cond = ["actual","source_label_shuffle","actual"];
    S = bars(bars.comparison==comparisons(k) & bars.method=="CEBRA",:);
    means = nan(1,3); errors = means;
    for g = 1:3
        row = S(S.scope==groups(g) & S.condition==cond(g),:);
        assert(height(row)==1,'Missing summary group.');
        means(g)=row.mean; errors(g)=row.sem;
    end
    h=bar(ax,1:3,means,'FaceColor','flat'); hold(ax,'on');
    h.CData=[62 95 165;157 165 178;20 147 105]/255;
    errorbar(ax,1:3,means,errors,'k.','LineWidth',1);
    yline(ax,.2,'--'); ylim(ax,[0 .7]);
    set(ax,'XTick',1:3,'XTickLabel',{'Across actual','Across shuffle','Within actual'});
    xtickangle(ax,20); ylabel(ax,'Accuracy'); title(ax,'Mean +/- rat jackknife SE');
end
title(layout,'f   Held-out CSUS5 decoding | 3 coordinates');
end
