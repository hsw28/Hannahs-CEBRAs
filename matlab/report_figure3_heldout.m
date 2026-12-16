function stats = report_figure3_heldout(fig3)
%REPORT_FIGURE3_HELDOUT Print statistics from the same data used in Figure 3.
%   stats = report_figure3_heldout(fig3);
% Works with existing plot_figure3_heldout results. No file or figure I/O.

P = fig3.provenance;
included = P.IncludedAB;
n = nnz(included);
divisions = [2 5];
dims = fig3.dimensions;
categories = fig3.categories;
fprintf('\nFIGURE 3a   Held-out consistency (%%), n = %d rats (%s)\n', ...
    n, strjoin(P.Rat(included), ', '));
if isfield(fig3,'nTrialPairings')
    fprintf('Averaged over %d whole-trial pairings per session pair, shared by real and shuffled models.\n', ...
        fig3.nTrialPairings);
end
fprintf(['Directions averaged within pairs, then pairs within each rat (6 all, 4 A vs B).\n' ...
    'Control shuffles neural sample order relative to fixed training labels.\n' ...
    'Two-sided paired t-tests across rats, unadjusted. Higher counts rats with real > shuffled.\n' ...
    'Higher is descriptive. Individual rats are not tested for significance.\n']);
if n < 2
    fprintf('SEM and paired tests unavailable with fewer than two rats.\n');
end

rows = cell(numel(divisions)*numel(dims)*numel(categories), 12);
idx = 0;
for b = 1:numel(divisions)
    fprintf('\nCSUS%d  %-16s   Real mean +/- SEM   Shuf mean +/- SEM   Higher      t(df)         p\n', ...
        divisions(b),'Comparison');
    for d = 1:numel(dims)
        pValues = nan(1,numel(categories));
        for k = 1:numel(categories)
            actual = fig3.consistencyPercent(included,b,d,k,1);
            control = fig3.consistencyPercent(included,b,d,k,2);
            higher = nnz(actual > control);
            seReal = NaN; seControl = NaN; t = NaN; p = NaN;
            if n > 1
                seReal = std(actual)/sqrt(n);
                seControl = std(control)/sqrt(n);
                [~,p,~,test] = ttest(actual,control,'Tail','both');
                t = test.tstat;
            end
            pValues(k) = p;
            idx = idx + 1;
            rows(idx,:) = {divisions(b),dims(d),string(categories{k}),n, ...
                mean(actual),seReal,mean(control),seControl,higher,t,n-1,p};
            fprintf('%2d D   %-16s  %7.3f +/- %6.3f  %7.3f +/- %6.3f    %d/%d   %8.3f(%d)   %.8g\n', ...
                dims(d),categories{k},mean(actual),seReal,mean(control),seControl,higher,n,t,n-1,p);
        end
        if all(isfinite(pValues))
            fprintf('       CSUS%d, %d latents, largest p across the four comparisons = %.8g\n', ...
                divisions(b),dims(d),max(pValues));
        end
    end
end
stats.panelA = cell2table(rows,'VariableNames',{'CSUS','Latents','Comparison','N', ...
    'RealMeanPct','RealSEMPct','ShuffleMeanPct','ShuffleSEMPct','NHigher','T','DF','P'});

%% Show the six plotted pair scores and the paper's individual example.
fprintf('\nFIGURE 3b   Consistency (%%) averaged across the %d rats in the heatmaps\n',n);
fprintf('Pair order             A(n-1)/A(n)   A(n-1)/B1   A(n-1)/B2    A(n)/B1    A(n)/B2       B1/B2\n');
pairs = nchoosek(1:4,2);
pairIdx = sub2ind([4 4],pairs(:,1),pairs(:,2));
stats.panelB.groupRealPct = mean(fig3.pairMatricesPercent(:,:,included,:,:),3);
hasShuffle = isfield(fig3,'shuffledPairMatricesPercent');
if hasShuffle
    stats.panelB.groupShufflePct = mean(fig3.shuffledPairMatricesPercent(:,:,included,:,:),3);
end
for b = 1:numel(divisions)
    for d = 1:numel(dims)
        M = stats.panelB.groupRealPct(:,:,1,b,d);
        fprintf('CSUS%d %2d D real    ',divisions(b),dims(d));
        fprintf('%12.3f',M(pairIdx));
        fprintf('\n');
        if hasShuffle
            S = stats.panelB.groupShufflePct(:,:,1,b,d);
            fprintf('CSUS%d %2d D shuffled',divisions(b),dims(d));
            fprintf('%12.3f',S(pairIdx));
            fprintf('\n');
        end
    end
end

rat3 = find(P.Rat == "0313",1);
if isempty(rat3) || isempty(fig3.tables{rat3,2})
    fprintf('Rat 3 (0313) CSUS5 results unavailable.\n');
elseif isfield(fig3,'nTrialPairings')
    fprintf('\nRat 3 (0313) CSUS5, same pair order, averaged over directions and trial pairings\n');
    stats.panelB.rat3RealPct = reshape(fig3.pairMatricesPercent(:,:,rat3,2,:),4,4,[]);
    stats.panelB.rat3ShufflePct = reshape(fig3.shuffledPairMatricesPercent(:,:,rat3,2,:),4,4,[]);
    for d = 1:numel(dims)
        M = stats.panelB.rat3RealPct(:,:,d);
        S = stats.panelB.rat3ShufflePct(:,:,d);
        fprintf('%2d D real   ',dims(d));
        fprintf('%12.3f',M(pairIdx));
        fprintf('\n     shuffle');
        fprintf('%12.3f',S(pairIdx));
        fprintf('\n');
    end
else
    fprintf('\nRat 3 (0313) CSUS5, same pair order, averaged over directions\n');
    T = fig3.tables{rat3,2};
    shuffled = nan(4,4,numel(dims));
    for d = 1:numel(dims)
        S = T(T.dimension==dims(d) & string(T.control)=="shuffled",:);
        M = nan(4);
        M(sub2ind([4 4],S.source+1,S.target+1)) = 100*S.heldout_consistency;
        shuffled(:,:,d) = M;
        sym = (M+M')/2;
        realMatrix = fig3.pairMatricesPercent(:,:,rat3,2,d);
        fprintf('%2d D real   ',dims(d));
        fprintf('%12.3f',realMatrix(pairIdx));
        fprintf('\n     shuffle');
        fprintf('%12.3f',sym(pairIdx));
        fprintf('\n');
    end
    averaged = (shuffled + permute(shuffled,[2 1 3]))/2;
    stats.panelB.rat3RealPct = reshape(fig3.pairMatricesPercent(:,:,rat3,2,:),4,4,[]);
    stats.panelB.rat3ShufflePct = averaged;
    stats.panelB.rat3DirectedShufflePct = shuffled;
    for kind = ["Direction-averaged","Directed"]
        if kind == "Directed"
            scores = shuffled(isfinite(shuffled));
        else
            scores = averaged(repmat(triu(true(4),1),1,1,numel(dims)));
        end
        fprintf('%s shuffled scores across dimensions range from %.4f%% to %.4f%%. Below 12%%: %d/%d.\n', ...
            kind,min(scores),max(scores),nnz(scores<12),numel(scores));
    end
end

%% Use the exact null draws and p-values already used for the figure.
fprintf('\nFIGURE 3c   CSUS5 A(n) vs B(1), %d latents, 5 bins and 10 distances per session\n', ...
    fig3.geometryDimension);
fprintf(['Spearman r from standardized held-out centroids. SEM and plotted 95%% CI are across model runs.\n' ...
    'One-sided p = (1 + null means >= observed mean)/(1 + draws), unadjusted across rats.\n' ...
    'Rat      Runs    Mean +/- SEM          95%% CI          Null mean    >    >=    Draws    p\n']);
rows = cell(height(P),11);
for r = 1:height(P)
    g = fig3.geometry{r};
    rows{r,1} = P.Rat(r);
    if isempty(g)
        rows(r,2:end) = num2cell(nan(1,10));
        fprintf('%s     CSUS5 geometry unavailable\n',P.Rat(r));
        continue
    end
    runs = numel(g.realScores);
    sem = std(g.realScores)/sqrt(runs);
    greater = nnz(g.nullMean > g.mean);
    atLeast = nnz(g.nullMean >= g.mean);
    draws = numel(g.nullMean);
    rows(r,:) = {P.Rat(r),runs,g.mean,sem,g.ci95(1),g.ci95(2),mean(g.nullMean), ...
        greater,atLeast,draws,g.p};
    fprintf('%s     %3d   %7.4f +/- %.4f   [%7.4f, %7.4f]    %7.4f  %4d  %4d   %5d    %.8g\n', ...
        P.Rat(r),runs,g.mean,sem,g.ci95(1),g.ci95(2),mean(g.nullMean),greater,atLeast,draws,g.p);
end
stats.panelC = cell2table(rows,'VariableNames',{'Rat','Runs','MeanR','SEM','CILow','CIHigh', ...
    'NullMean','NGreater','NAtLeast','Draws','P'});
end
