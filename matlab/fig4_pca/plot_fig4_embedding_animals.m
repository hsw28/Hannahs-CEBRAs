function [effects,animals,leaveOneOut,figs] = plot_fig4_embedding_animals(pairs,showDiagonals,mode)
% Two unsaved figures: descriptive animal accuracies and paired effects.
% Optional third figure displays diagonal controls separately.
if nargin<2, showDiagonals=false; end
if nargin<3, mode='all'; end
[effects,animals,leaveOneOut,diagonals]=fig4_animal_analysis(pairs,mode,showDiagonals);
combos=unique(animals(:,{'SourceSession','TargetSession'}),'rows','stable');
nc=height(combos); methods=["PCA","LDA","CEBRA"];
rats=unique(animals.TargetRat); colors=lines(numel(rats));
figs=gobjects(2+double(showDiagonals),1);
figs(1)=newFigure('Animal-level decoding performance',nc);
for c=1:nc
    ax=nexttile; hold(ax,'on'); values=zeros(numel(rats),3); handles=gobjects(numel(rats),1);
    for r=1:numel(rats)
        for m=1:3
            use=selectSession(animals,combos,c) & animals.TargetRat==rats(r) & animals.Method==methods(m);
            assert(sum(use)==1); values(r,m)=animals.MeanAccuracy(use);
        end
        handles(r)=plot(1:3,values(r,:),'-o','Color',colors(r,:), ...
            'MarkerFaceColor',colors(r,:),'LineWidth',1,'MarkerSize',5);
    end
    plot(1:3,mean(values,1),'k-d','LineWidth',2,'MarkerFaceColor','k','HandleVisibility','off');
    yline(.2,':','Chance','HandleVisibility','off');
    xticks(1:3); xticklabels(methods); xlim([.7,3.3]); ylim([0,1]);
    ylabel('Accuracy'); title(panelTitle(combos,c)); box off;
    if c==1, legend(handles,cellstr(rats),'Location','best','Interpreter','none'); end
end
sgtitle({'Cross-animal decoding: one colored line per target animal', ...
    'Each point averages the other source rats; black = mean; points are descriptive'});

figs(2)=newFigure('Paired method effects and animal-deletion uncertainty',nc);
contrasts=["CEBRA","PCA";"CEBRA","LDA";"LDA","PCA"];
labels={'CEBRA - PCA','CEBRA - LDA','LDA - PCA'};
for c=1:nc
    nexttile; hold on;
    for k=1:3
        use=selectSession(effects,combos,c) & effects.Method1==contrasts(k,1) & effects.Method2==contrasts(k,2);
        assert(sum(use)==1); e=effects(use,:);
        low=e.ApproxCI95Low_pp; high=e.ApproxCI95High_pp;
        if isfinite(low) && isfinite(high)
            plot([low,high],[k,k],'k-','LineWidth',1.5,'HandleVisibility','off');
            plot([low,low],[k-.08,k+.08],'k-','HandleVisibility','off');
            plot([high,high],[k-.08,k+.08],'k-','HandleVisibility','off');
        end
        plot(e.Difference_pp,k,'kd','MarkerFaceColor','k','MarkerSize',7,'HandleVisibility','off');
        for r=1:numel(rats)
            useLOO=selectSession(leaveOneOut,combos,c) & ...
                leaveOneOut.Method1==contrasts(k,1) & leaveOneOut.Method2==contrasts(k,2) & ...
                leaveOneOut.OmittedRat==rats(r);
            assert(sum(useLOO)==1);
            plot(leaveOneOut.Difference_pp(useLOO),k+.13,'o','Color',colors(r,:), ...
                'MarkerFaceColor',colors(r,:),'MarkerSize',4,'HandleVisibility','off');
        end
    end
    xline(0,':','HandleVisibility','off'); ylim([.5,3.5]);
    yticks(1:3); yticklabels(labels); set(gca,'YDir','reverse');
    xlabel('Accuracy difference (percentage points)'); title(panelTitle(combos,c)); box off;
end
% Match difference scales across panels (including negative CI endpoints).
axesList=findobj(figs(2),'Type','axes'); limits=vertcat(axesList.XLim);
for i=1:numel(axesList), xlim(axesList(i),[min(limits(:,1)),max(limits(:,2))]); end
sgtitle({'Paired effects: black diamond = full estimate; line = approximate pointwise 95% CI', ...
    'Colored dots omit the corresponding rat in BOTH roles; small-cohort uncertainty, no significance tests'});

if showDiagonals
    figs(3)=newFigure('Same-rat controls (separate from cross-rat effects)',nc);
    for c=1:nc
        nexttile; hold on;
        for r=1:numel(rats)
            values=zeros(1,3);
            for m=1:3
                use=selectSession(diagonals,combos,c) & diagonals.Rat==rats(r) & diagonals.Method==methods(m);
                assert(sum(use)==1); values(m)=diagonals.Accuracy(use);
            end
            plot(1:3,values,'-o','Color',colors(r,:),'MarkerFaceColor',colors(r,:));
        end
        xticks(1:3); xticklabels(methods); xlim([.7,3.3]); ylim([0,1]);
        yline(.2,':','Chance'); ylabel('Accuracy'); title(panelTitle(combos,c)); box off;
    end
    sgtitle({'Same-rat controls only: not included in cross-rat effects', ...
        'Same-session diagonal controls use fewer decoder-training trials'});
end
end

function f=newFigure(name,nc)
if nc==4, position=[100,80,1200,820]; else, position=[100,100,440*nc,480]; end
f=figure('Color','w','Position',position,'Name',name,'NumberTitle','off','Visible','on');
if nc==4, tiledlayout(2,2,'Padding','compact','TileSpacing','compact');
else, tiledlayout(1,nc,'Padding','compact','TileSpacing','compact'); end
end

function use=selectSession(t,combos,c)
use=t.SourceSession==combos.SourceSession(c) & t.TargetSession==combos.TargetSession(c);
end

function label=panelTitle(combos,c)
if combos.SourceSession(c)=="pooled"
    label='Summary: equal average of three comparisons';
else
    names=replace([combos.SourceSession(c),combos.TargetSession(c)], ...
        ["An","B1"],["A(n)","B(1)"]);
    label=sprintf('%s \\rightarrow %s',names(1),names(2));
end
end
