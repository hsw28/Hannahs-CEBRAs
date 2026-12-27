function result = plot_figure4d_3coordinates(resultsDir,makeFigure)
% Plot the saved 3D across-rat geometry correlations and shuffled controls.
if nargin < 1 || isempty(resultsDir)
    resultsDir = '/Users/Hannah/Programming/data_eyeblink/figure4d_geometry_3coordinates';
end
if nargin < 2, makeFigure = true; end
settings = jsondecode(fileread(fullfile(resultsDir,'settings.json')));
assert(settings.dimension==3,'Expected 3D geometry.');
path = fullfile(resultsDir,'rat_pairs.csv');
opts = detectImportOptions(path,'TextType','string');
opts = setvartype(opts,{'rat_a','rat_b'},'string');
pairs = readtable(path,opts);
summary = readtable(fullfile(resultsDir,'summary.csv'),'TextType','string');
rats = sort(unique([pairs.rat_a; pairs.rat_b]));
assert(numel(rats)==5,'Expected five rats.');
families = ["A vs A","A vs B","B vs B"];
result.settings = settings;
result.summary = summary;
result.pairScores = pairs;
result.matrices = nan(5,5,3);
for k = 1:3
    S = pairs(pairs.comparison==families(k),:);
    [a,i] = ismember(S.rat_a,rats);
    [b,j] = ismember(S.rat_b,rats);
    assert(height(S)==10 && all(a & b & i~=j),'Incomplete geometry pairs.');
    M = nan(5);
    for q = 1:height(S)
        lo=min(i(q),j(q)); hi=max(i(q),j(q));
        M(hi,lo)=S.mean_rho(q);
        M(lo,hi)=S.null_mean(q);
    end
    result.matrices(:,:,k)=M;
end
disp(summary);
if ~makeFigure, return; end
result.figure = figure('Color','w','Name','Figure 4d | 3 coordinates','Position',[80 80 1100 420]);
layout = tiledlayout(result.figure,1,3,'TileSpacing','compact');
for k = 1:3
    ax = nexttile(layout);
    M=result.matrices(:,:,k);
    h=imagesc(ax,M,[-1 1]); h.AlphaData=~isnan(M);
    axis(ax,'image'); hold(ax,'on');
    anchors=[5 48 97;67 147 195;209 229 240;247 247 247;253 219 199;214 96 77;103 0 31]/255;
    colormap(ax,interp1(linspace(0,1,size(anchors,1)),anchors,linspace(0,1,256),'pchip'));
    set(ax,'XTick',1:5,'YTick',1:5,'XTickLabel',rats,'YTickLabel',rats);
    xtickangle(ax,35); xlabel(ax,'Rat');
    if k==1, ylabel(ax,'Rat'); end
    title(ax,families(k));
    for i=1:5
        for j=1:5
            if ~isnan(M(i,j))
                color='k';
                if abs(M(i,j))>.65, color='w'; end
                text(ax,j,i,sprintf('%.2f',M(i,j)),'Color',color,'HorizontalAlignment','center');
            end
        end
    end
    if k==3, cb=colorbar(ax); cb.Label.String='Spearman rho'; end
end
title(layout,'CSUS5 held-out geometry | 3 coordinates | real below diagonal, shuffled above');
end
