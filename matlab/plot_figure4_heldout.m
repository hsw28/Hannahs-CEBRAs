function result = plot_figure4_heldout(dataRoot, geometryDimension, makeFigures)
%PLOT_FIGURE4_HELDOUT Report and display Figure 4a-d and supplementary heatmaps.
%   fig4 = plot_figure4_heldout;
%   fig4 = plot_figure4_heldout([],2,false); % Report without making figures.
%
% Reads per-run held-out NPZs from cond_consistency_across_rats_heldout.py.
% Consistency uses the lowest-training-loss fit per session and dimension,
% as in Figure 3a-b. Panel d uses all matched run indices, as in Figure 3c.
% Requires Statistics and Machine Learning Toolbox. No Python or exports.

if nargin < 1 || isempty(dataRoot)
    dataRoot = '/Users/Hannah/Programming/data_eyeblink/figure4_heldout_models';
end
% Use two latent dimensions for the main geometry panel, matching the
% dimensionality emphasized in the main figures. The saved held-out fits
% still include 2, 5, and 10 dimensions for sensitivity analyses.
if nargin < 2 || isempty(geometryDimension), geometryDimension = 2; end
if nargin < 3, makeFigures = true; end
ratIDs = ["0222","0307","0313","0314","0816"];
sessions = ["A1","An","B1","B2"];
sessionNames = ["A(n-1)","A(n)","B(1)","B(2)"];
divisions = [2 5];
dimensions = [2 5 10];
assert(ismember(geometryDimension,dimensions),'Choose geometry dimension 2, 5, or 10.');
nRats = numel(ratIDs);
nSessions = numel(sessions);
nPairings = 2000;
nNull = 5000;
geometryIndex = find(dimensions==geometryDimension);
folders = strings(nRats,numel(divisions));
metadata = cell(size(folders));
missing = strings(0,1);
for r = 1:nRats
    for b = 1:numel(divisions)
        folders(r,b) = fullfile(dataRoot,"rat"+ratIDs(r),"CSUS"+divisions(b));
        path = fullfile(folders(r,b),'metadata.json');
        if isfile(path)
            metadata{r,b} = jsondecode(fileread(path));
        else
            missing(end+1,1) = string(path); %#ok<AGROW>
        end
    end
end
if ~isempty(missing)
    error('Figure4:MissingInputs','Figure 4 inputs are still missing:\n%s',strjoin(missing,newline));
end

% Same sample count for every matrix cell within a segmentation, rounded
% down to complete trials. Geometry uses all held-out trials in each session.
trialCounts = zeros(nRats,nSessions,numel(divisions));
for r = 1:nRats
    for b = 1:numel(divisions)
        m = metadata{r,b};
        assert(m.divisions==divisions(b) && string(m.rat)==ratIDs(r) && ...
            all(ismember(dimensions,m.dimensions)), 'Unexpected metadata in %s',folders(r,b));
        for s = 1:nSessions
            trialCounts(r,s,b) = m.sessions.(sessions(s)).heldout_trials;
        end
    end
end
nRuns = metadata{1,2}.iterations;
assert(nRuns>=2 && all(cellfun(@(m) m.iterations==nRuns,metadata(:))), ...
    'All folders must contain the same set of model run indices.');
nScoreTrials = reshape(min(min(trialCounts,[],1),[],2),1,[]);
assert(all(nScoreTrials>0),'Each session needs complete held-out trials.');

result.ratIDs = ratIDs;
result.sessionNames = sessionNames;
result.divisions = divisions;
result.dimensions = dimensions;
result.nTrialPairings = nPairings;
result.nRuns = nRuns;
result.trialCounts = trialCounts;
result.nScoreTrials = nScoreTrials;
result.inputFolders = folders;
result.metadata = metadata;
result.geometryDimension = geometryDimension;
result.selectedRuns = nan(nRats,nSessions,numel(divisions),numel(dimensions));
result.selectedTrainingLoss = result.selectedRuns;
result.pairMatricesPercent = nan(nRats*nSessions,nRats*nSessions,numel(divisions),numel(dimensions));
result.timeShuffleMatricesPercent = nan(size(result.pairMatricesPercent));
% Rows follow rat order, with four sessions per rat.
result.matrixLabels = table(repelem(ratIDs(:),nSessions),repmat(sessionNames(:),nRats,1), ...
    'VariableNames',{'Rat','Session'});

centroids = cell(nRats,nSessions,nRuns);
pairingStream = RandStream('mt19937ar','Seed',20261214);
shuffleStream = RandStream('mt19937ar','Seed',20261216);
for b = 1:numel(divisions)
    nTrials = nScoreTrials(b);
    [~,order] = sort(rand(pairingStream,nTrials,nPairings),1);
    % Reuse the same permutations for every cell and dimension in this binning.
    pairingRows = reshape((1:10)' + 10*(reshape(order,1,[])-1),[],nPairings);
    % Evaluation control: reorder the ten time positions in one session.
    % Each draw reuses that order across its trials and keeps trial pairing fixed.
    [~,timeOrder] = sort(rand(shuffleStream,10,nPairings),1);
    trialStarts = floor((pairingRows(1:10:end,:)-1)/10)*10;
    shuffledRows = reshape(reshape(timeOrder,10,1,nPairings) + ...
        reshape(trialStarts,1,nTrials,nPairings),[],nPairings);
    for d = 1:numel(dimensions)
        selected = cell(nRats*nSessions,1);
        for r = 1:nRats
            for s = 1:nSessions
                bestLoss = Inf;
                for run = 0:nRuns-1
                    path = fullfile(folders(r,b),'heldout_embeddings', ...
                        sprintf('%s_dim%d_run%03d.npz',sessions(s),dimensions(d),run));
                    [z,labels,loss] = readFit(path);
                    assert(isequal(size(z),[10*trialCounts(r,s,b),dimensions(d)]) && ...
                        all(isfinite(z(:))) && isscalar(loss) && isfinite(loss), ...
                        'Invalid embedding or training loss in %s',path);
                    if divisions(b)==2
                        labelPattern = [ones(6,1);2*ones(4,1)];
                    else
                        labelPattern = repelem((1:5)',2);
                    end
                    assert(isequal(labels(:),repmat(labelPattern,trialCounts(r,s,b),1)), ...
                        'Expected complete trials in time-bin order in %s',path);
                    if loss < bestLoss
                        bestLoss = loss;
                        selected{(r-1)*nSessions+s} = z(1:10*nTrials,:);
                        result.selectedRuns(r,s,b,d) = run;
                        result.selectedTrainingLoss(r,s,b,d) = loss;
                    end
                    if divisions(b)==5 && d==geometryIndex && ismember(s,[2 3])
                        C = arrayfun(@(bin) mean(z(labels==bin,:),1),1:5,'UniformOutput',false);
                        C = vertcat(C{:});
                        sigma = std(C,1,1);
                        sigma(sigma==0) = 1;
                        centroids{r,s,run+1} = (C-mean(C,1))./sigma;
                    end
                end
            end
        end
        [result.pairMatricesPercent(:,:,b,d),result.timeShuffleMatricesPercent(:,:,b,d)] = ...
            pairingMatrix(selected,pairingRows,shuffledRows,nSessions);
    end
end

result.stats.matrixRanges = matrixRanges(result);
result.stats.sessionPairs = sessionPairSummary(result);
result.acrossRatSessionMatricesPercent = acrossRatSessionMatrices(result,result.pairMatricesPercent);
result.acrossRatTimeShuffleMatricesPercent = acrossRatSessionMatrices(result,result.timeShuffleMatricesPercent);
result.stats.consistency = consistencySummary(result.pairMatricesPercent,ratIDs,divisions,dimensions);
columns = {'CSUS','Latents','AcrossMinusWithinPP','CILow','CIHigh','P'};
result.stats.consistency.comparisonTable = result.stats.consistency.summary(:,columns);
result.stats.geometry = geometrySummary(centroids,ratIDs,nRuns,nNull);
printReport(result);
if ~makeFigures, return; end
result.figureA = drawSessionPairs(result,1,'a');
result.figureB = drawSessionPairs(result,2,'b');
result.figureAcrossRatHeatmaps = drawAcrossRatHeatmaps(result);
result.figureMain = figure('Color','w','Name','Figure 4c-d | Held-out consistency and geometry', ...
    'Position',[100 120 1170 570]);
main = tiledlayout(result.figureMain,2,2,'TileSpacing','compact','Padding','compact');
result.axesC = drawConsistency(main,result);
result.axesD = nexttile(main,2,[2 1]);
drawGeometry(result.axesD,result);

colorMax = max(result.pairMatricesPercent(:),[],'omitnan');
if colorMax<=0, colorMax = 1; end
result.supplement.figureCSUS2 = drawMatrices(result,1,colorMax);
result.supplement.figureCSUS5 = drawMatrices(result,2,colorMax);
end

function [M,shuffled] = pairingMatrix(embeddings,rows,shuffledRows,nSessions)
% Same bidirectional linear R^2 as Figure 3. Precompute the permuted
% targets and predictor bases once for each session.
[nFrames,nDraws] = size(rows);
n = numel(embeddings);
d = size(embeddings{1},2);
unit = cell(n,1);
basis = cell(n,1);
for k = 1:n
    X = embeddings{k}-mean(embeddings{k},1);
    scale = vecnorm(X,2,1);
    assert(all(scale>0),'Constant latent coordinate in matrix session %d.',k);
    unit{k} = X./scale;
    basis{k} = orth(X);
end
M = nan(n);
shuffled = nan(n);
for b = 2:n
    target = permute(reshape(unit{b}(rows(:),:),nFrames,nDraws,d),[1 3 2]);
    predictors = permute(reshape(basis{b}(rows(:),:),nFrames,nDraws,[]),[3 1 2]);
    shuffledTarget = permute(reshape(unit{b}(shuffledRows(:),:),nFrames,nDraws,d),[1 3 2]);
    shuffledPredictors = permute(reshape(basis{b}(shuffledRows(:),:),nFrames,nDraws,[]),[3 1 2]);
    for a = 1:b-1
        forward = pagemtimes(basis{a}',target);
        reverse = pagemtimes(predictors,unit{a});
        M(a,b) = 50*(sum(forward(:).^2)+sum(reverse(:).^2))/(nDraws*d);
        M(b,a) = M(a,b);
        % The supplementary real-data matrices include all session pairs.
        % The shuffled heatmaps also include same-session pairs across rats.
        if floor((a-1)/nSessions)~=floor((b-1)/nSessions)
            forward = pagemtimes(basis{a}',shuffledTarget);
            reverse = pagemtimes(shuffledPredictors,unit{a});
            shuffled(a,b) = 50*(sum(forward(:).^2)+sum(reverse(:).^2))/(nDraws*d);
            shuffled(b,a) = shuffled(a,b);
        end
    end
end
end

function stats = sessionPairSummary(result)
n = numel(result.ratIDs);
sessions = nchoosek(1:numel(result.sessionNames),2);
rats = nchoosek(1:n,2);
labels = result.sessionNames(sessions(:,1))+" vs "+result.sessionNames(sessions(:,2));
values = nan(size(rats,1),size(sessions,1),numel(result.divisions),numel(result.dimensions),2);
rows = cell(size(sessions,1)*numel(result.divisions)*numel(result.dimensions),8);
row = 0;
for b = 1:numel(result.divisions)
    for d = 1:numel(result.dimensions)
        M = result.pairMatricesPercent(:,:,b,d);
        S = result.timeShuffleMatricesPercent(:,:,b,d);
        for k = 1:size(sessions,1)
            a = sessions(k,1); u = sessions(k,2);
            for q = 1:size(rats,1)
                i = (rats(q,1)-1)*numel(result.sessionNames);
                j = (rats(q,2)-1)*numel(result.sessionNames);
                values(q,k,b,d,1) = mean([M(i+a,j+u), M(i+u,j+a)]);
                values(q,k,b,d,2) = mean([S(i+a,j+u), S(i+u,j+a)]);
            end
            dyads = reshape(values(:,k,b,d,:),size(rats,1),2);
            leave = nan(n,2);
            for r = 1:n
                leave(r,:) = mean(dyads(all(rats~=r,2),:),1);
            end
            realMean = mean(dyads(:,1));
            shuffleMean = mean(dyads(:,2));
            row = row+1;
            rows(row,:) = {result.divisions(b),result.dimensions(d),labels(k), ...
                realMean,jackknifeSE(leave(:,1)),shuffleMean,jackknifeSE(leave(:,2)),realMean-shuffleMean};
        end
    end
end
stats.summary = cell2table(rows,'VariableNames',{'CSUS','Latents','Comparison', ...
    'RealMeanPct','RealJackknifeSE','ShuffleMeanPct','ShuffleJackknifeSE','RealMinusShufflePP'});
stats.byRatPair = values;
stats.ratPairs = result.ratIDs(rats);
stats.comparisons = labels;
end

function stats = consistencySummary(matrices,ratIDs,divisions,dims)
n = numel(ratIDs);
pairs = nchoosek(1:n,2);
within = nan(n,numel(divisions),numel(dims));
across = nan(size(pairs,1),numel(divisions),numel(dims));
rows = zeros(numel(divisions)*numel(dims),11);
k = 0;
for b = 1:numel(divisions)
    for d = 1:numel(dims)
        M = matrices(:,:,b,d);
        for r = 1:n
            ix = (r-1)*4;
            block = M(ix+(1:2),ix+(3:4)); % Four A-B session comparisons.
            within(r,b,d) = mean(block(:));
        end
        for q = 1:size(pairs,1)
            i = (pairs(q,1)-1)*4; j = (pairs(q,2)-1)*4;
            ab = M(i+(1:2),j+(3:4));
            ba = M(i+(3:4),j+(1:2));
            across(q,b,d) = mean([ab(:);ba(:)]); % Same session mix in both rat orders.
        end
        W = within(:,b,d); A = across(:,b,d);
        meanDiff = mean(A)-mean(W);
        leaveAcross = nan(n,1);
        leaveDiff = nan(n,1);
        for r = 1:n
            leaveAcross(r) = mean(A(all(pairs~=r,2)));
            leaveDiff(r) = leaveAcross(r)-mean(W((1:n)~=r));
        end
        se = jackknifeSE(leaveDiff);
        if se>0
            tStat = meanDiff/se;
            p = 2*tcdf(-abs(tStat),n-1);
        else
            tStat = NaN;
            p = NaN;
        end
        ci = meanDiff + [-1 1]*tinv(.975,n-1)*se;
        k = k+1;
        rows(k,:) = [divisions(b),dims(d),mean(W),std(W)/sqrt(n),mean(A), ...
            jackknifeSE(leaveAcross),meanDiff,ci,tStat,p];
    end
end
stats.summary = array2table(rows,'VariableNames',{'CSUS','Latents','WithinMeanPct','WithinSEM', ...
    'AcrossMeanPct','AcrossJackknifeSE','AcrossMinusWithinPP','CILow','CIHigh','T','P'});
stats.withinRatPct = within;
stats.acrossRatPairPct = across;
stats.ratPairs = ratIDs(pairs);
end

function se = jackknifeSE(leave)
n = numel(leave);
se = sqrt((n-1)/n * sum((leave-mean(leave)).^2));
end

function stats = geometrySummary(centroids,ratIDs,nRuns,nNull)
% Same z-scored centroid distance correlation as Figure 3c. Relabel each
% rat/session once per run and draw, and share that relabeling across dyads.
n = numel(ratIDs);
pairs = nchoosek(1:n,2);
nPairs = size(pairs,1);
families = ["A vs A";"A vs B";"B vs B"];
sessionPairs = {[2 2],[2 3;3 2],[3 3]};
permutations = perms(1:5);
% Use MATLAB's own pdist ordering for the lookup.
distanceIndex = squareform(1:10);
[i,j] = find(triu(true(5),1));
k = distanceIndex(sub2ind([5 5],i,j));
permIndex = zeros(10,size(permutations,1));
for p = 1:size(permutations,1)
    perm = permutations(p,:);
    permIndex(k,p) = distanceIndex(sub2ind([5 5],perm(i),perm(j)));
end
stream = RandStream('mt19937ar','Seed',20261215);
observed = nan(nPairs,nRuns,3);
null = zeros(nNull,3);
for run = 1:nRuns
    unit = cell(n,3);
    relabeled = cell(n,3);
    for r = 1:n
        for s = [2 3]
            ranks = tiedrank(pdist(centroids{r,s,run}));
            ranks = ranks(:)-mean(ranks);
            assert(norm(ranks)>0,'Constant centroid distances for rat %s, session %d, run %d.',ratIDs(r),s,run-1);
            unit{r,s} = ranks/norm(ranks);
            draws = randi(stream,size(permutations,1),1,nNull);
            relabeled{r,s} = unit{r,s}(permIndex(:,draws));
        end
    end
    for f = 1:3
        combos = sessionPairs{f};
        for q = 1:nPairs
            a = pairs(q,1); b = pairs(q,2);
            realSum = 0;
            nullSum = zeros(1,nNull);
            for c = 1:size(combos,1)
                s = combos(c,1); u = combos(c,2);
                realSum = realSum + dot(unit{a,s},unit{b,u});
                nullSum = nullSum + sum(relabeled{a,s}.*relabeled{b,u},1);
            end
            observed(q,run,f) = realSum/size(combos,1);
            null(:,f) = null(:,f) + nullSum'/(size(combos,1)*nPairs*nRuns);
        end
    end
end
pairMeans = reshape(mean(observed,2),nPairs,3);
meanR = mean(pairMeans,1)';
se = nan(3,1);
pairSEM = std(pairMeans,0,1)'/sqrt(nPairs);
for f = 1:3
    leave = nan(n,1);
    for r = 1:n
        leave(r) = mean(pairMeans(all(pairs~=r,2),f));
    end
    se(f) = jackknifeSE(leave);
end
nAtLeast = sum(null>=meanR',1)';
p = (1+nAtLeast)/(1+nNull);
stats.summary = table(families,repmat(nPairs,3,1),repmat(nRuns,3,1),meanR,se,pairSEM, ...
    meanR-se,meanR+se,mean(null,1)',nAtLeast,repmat(nNull,3,1),p, ...
    'VariableNames',{'Comparison','RatPairs','RunsPerPair','MeanR','JackknifeSE','DescriptivePairSEM', ...
    'PlotLow','PlotHigh','NullMean','NAtLeast','NullDraws','P'});
stats.ratPairs = ratIDs(pairs);
stats.runScores = observed;
stats.ratPairMeans = pairMeans;
stats.nullMean = null;
end

function printReport(result)
fprintf('\nFIGURE 4a-b   Across-rat consistency by session pair (%%)\n');
fprintf(['Each bar averages the two session assignments within each rat pair, then the rat pairs.\n' ...
    'Control scores shuffle held-out time positions using the same fitted models and trial pairings.\n' ...
    'Error bars show delete-one-rat jackknife SE.\n']);
disp(result.stats.sessionPairs.summary);
fprintf('\nSUPPLEMENTARY HEATMAPS   Held-out consistency (%%)\n');
fprintf('%d whole-trial pairings per cell. Lowest training loss selected from %d runs.\n', ...
    result.nTrialPairings,result.nRuns);
fprintf('Matrix order (see result.pairMatricesPercent):\n');
disp(result.matrixLabels);
fprintf('The supplementary heatmaps show actual-data scores.\n');
disp(result.stats.matrixRanges);
fprintf('\nFIGURE 4c   Across-rat minus within-rat A vs B consistency\n');
fprintf('Grouped bars show within-rat mean +/- SEM and across-rat mean +/- jackknife SE.\n');
fprintf(['Differences and 95%% CIs are in percentage points. Inference uses a delete-one-rat jackknife SE\n' ...
    'and an approximate two-sided t test (df = rats - 1). P values are unadjusted.\n']);
C = result.stats.consistency.comparisonTable;
fprintf('CSUS    Latents    Difference       95%% CI low     95%% CI high    P\n');
for row = 1:height(C)
    fprintf('CSUS%-3d %7d    %+10.4f      %+10.4f      %+10.4f    %.15g\n', ...
        C.CSUS(row),C.Latents(row),C.AcrossMinusWithinPP(row),C.CILow(row),C.CIHigh(row),C.P(row));
end
fprintf('\nFIGURE 4d   CSUS5, %d latents, Spearman correlations of held-out centroid distances\n',result.geometryDimension);
fprintf(['Error bars show +/- delete-one-rat jackknife SE. DescriptivePairSEM is provided for comparison.\n' ...
    'Null relabelings are shared across comparisons that reuse a rat/session/run. P values are one-sided and unadjusted.\n']);
disp(result.stats.geometry.summary);
G = result.stats.geometry.summary;
for row = 1:height(G)
    fprintf('%s: p = %.8g (%d/%d null means at least as large)\n', ...
        G.Comparison(row),G.P(row),G.NAtLeast(row),G.NullDraws(row));
end
end

function summary = matrixRanges(result)
sameRat = result.matrixLabels.Rat == result.matrixLabels.Rat';
rows = nan(numel(result.divisions)*numel(result.dimensions),7);
k = 0;
for b = 1:numel(result.divisions)
    for d = 1:numel(result.dimensions)
        M = result.pairMatricesPercent(:,:,b,d);
        lower = tril(true(size(M)),-1);
        a = M(lower & ~sameRat);
        w = M(lower & sameRat);
        k = k+1;
        rows(k,:) = [result.divisions(b),result.dimensions(d),result.nScoreTrials(b), ...
            min(a),max(a),min(w),max(w)];
    end
end
summary = array2table(rows,'VariableNames',{'CSUS','Latents','Trials','AcrossMinPct', ...
    'AcrossMaxPct','WithinMinPct','WithinMaxPct'});
end

function matrices = acrossRatSessionMatrices(result,pairMatrices)
% Each block compares one rat with a different rat. Symmetrizing the block
% averages both session assignments within that unordered animal pair.
nSessions = numel(result.sessionNames);
ratPairs = nchoosek(1:numel(result.ratIDs),2);
matrices = zeros(nSessions,nSessions,numel(result.divisions),numel(result.dimensions));
for q = 1:size(ratPairs,1)
    left = (ratPairs(q,1)-1)*nSessions+(1:nSessions);
    right = (ratPairs(q,2)-1)*nSessions+(1:nSessions);
    block = pairMatrices(left,right,:,:);
    matrices = matrices + (block + permute(block,[2 1 3 4]))/2;
end
matrices = matrices/size(ratPairs,1);
end

function fig = drawAcrossRatHeatmaps(result)
M = cat(5,result.acrossRatSessionMatricesPercent,result.acrossRatTimeShuffleMatricesPercent);
colorMax = max(M(:));
if colorMax<=0, colorMax = 1; end
fig = figure('Color','w','Name','Figure 4a-b | Across-rat session heatmaps', ...
    'Position',[120 80 1050 660]);
layout = tiledlayout(fig,numel(result.divisions),numel(result.dimensions), ...
    'TileSpacing','compact','Padding','compact');
map = [linspace(1,.08,256)' linspace(1,.20,256)' linspace(1,.42,256)'];
nSessions = numel(result.sessionNames);
upper = triu(true(nSessions),1);
[rows,cols] = find(~eye(nSessions));
for b = 1:numel(result.divisions)
    for d = 1:numel(result.dimensions)
        ax = nexttile(layout);
        actual = M(:,:,b,d,1);
        shuffled = M(:,:,b,d,2);
        A = actual;
        A(upper) = shuffled(upper);
        imagesc(ax,A,[0 colorMax]);
        colormap(ax,map); axis(ax,'image'); hold(ax,'on');
        set(ax,'XTick',1:nSessions,'YTick',1:nSessions,'XTickLabel',result.sessionNames, ...
            'YTickLabel',result.sessionNames,'TickLength',[0 0]);
        for k = 1:numel(rows)
            labelHeatmapScore(ax,cols(k),rows(k),A(rows(k),cols(k)),colorMax,10);
        end
        for s = 1:nSessions
            % Split the same-session cell along its top-left to bottom-right edge.
            % Match imagesc's scaled colormap index for the two triangle fills.
            scores = [actual(s,s), shuffled(s,s)];
            ix = min(size(map,1),max(1,1+floor(size(map,1)*scores/colorMax)));
            patch(ax,'XData',s+[-.5 -.5 .5],'YData',s+[-.5 .5 .5], ...
                'FaceColor',map(ix(1),:),'EdgeColor','none');
            patch(ax,'XData',s+[-.5 .5 .5],'YData',s+[-.5 -.5 .5], ...
                'FaceColor',map(ix(2),:),'EdgeColor','none');
            labelHeatmapScore(ax,s-.20,s+.20,scores(1),colorMax,8);
            labelHeatmapScore(ax,s+.20,s-.20,scores(2),colorMax,8);
        end
        title(ax,sprintf('CSUS%d | %d latents',result.divisions(b),result.dimensions(d)));
    end
end
cb = colorbar(ax); cb.Layout.Tile = 'east'; cb.Label.String = 'Consistency (%)';
cb.Ticks = linspace(0,colorMax,5);
title(layout,'Across-rat consistency | Actual below, held-out time shuffle above');
xlabel(layout,'Split diagonal: same session across different rats');
end

function labelHeatmapScore(ax,x,y,score,colorMax,fontSize)
color = 'k'; if score>0.60*colorMax, color = 'w'; end
text(ax,x,y,sprintf('%.1f',score),'Color',color,'HorizontalAlignment','center','FontSize',fontSize);
end

function fig = drawMatrices(result,b,colorMax)
fig = figure('Color','w','Name',sprintf('Supplement | CSUS%d consistency',result.divisions(b)), ...
    'Position',[80 100 1130 800]);
layout = tiledlayout(fig,2,3,'TileSpacing','compact','Padding','compact');
map = [linspace(1,.08,256)' linspace(1,.20,256)' linspace(1,.42,256)'];
for d = 1:3
    if d==1
        ax = nexttile(layout,1,[2 2]);
    else
        ax = nexttile(layout,3*(d-2)+3);
    end
    M = result.pairMatricesPercent(:,:,b,d);
    lower = tril(true(size(M)),-1);
    h = imagesc(ax,M,[0 colorMax]); h.AlphaData = lower;
    colormap(ax,map); axis(ax,'image'); hold(ax,'on');
    nRats = numel(result.ratIDs);
    nSessions = numel(result.sessionNames);
    for q = 1:nRats-1
        line(ax,[q*nSessions+.5 q*nSessions+.5],[q*nSessions+.5 size(M,1)+.5],'Color',[.4 .4 .4]);
        line(ax,[.5 q*nSessions+.5],[q*nSessions+.5 q*nSessions+.5],'Color',[.4 .4 .4]);
    end
    if d==1
        labels = result.matrixLabels.Rat+" "+result.matrixLabels.Session;
        set(ax,'XTick',1:numel(labels),'XTickLabel',labels, ...
            'YTick',1:numel(labels),'YTickLabel',labels,'TickLength',[0 0],'FontSize',8);
        xtickangle(ax,60);
        [rows,cols] = find(lower);
        for k = 1:numel(rows)
            score = M(rows(k),cols(k));
            color = 'k'; if score>0.65*colorMax, color = 'w'; end
            text(ax,cols(k),rows(k),sprintf('%.1f',score),'Color',color, ...
                'HorizontalAlignment','center','FontSize',7);
        end
    else
        set(ax,'XTick',[],'YTick',[]);
    end
    title(ax,sprintf('%d latents',result.dimensions(d)));
end
cb = colorbar(ax); cb.Layout.Tile = 'south'; cb.Label.String = 'Consistency (%)';
cb.Ticks = linspace(0,colorMax,5);
title(layout,sprintf('Supplementary heatmaps | CSUS%d held-out consistency',result.divisions(b)));
end

function fig = drawSessionPairs(result,b,panel)
fig = figure('Color','w','Name',sprintf('Figure 4%s | CSUS%d session pairs',panel,result.divisions(b)), ...
    'Position',[80 100 1280 510]);
layout = tiledlayout(fig,1,numel(result.dimensions),'TileSpacing','compact','Padding','compact');
T = result.stats.sessionPairs.summary;
yMax = 1.05*max([T.RealMeanPct+T.RealJackknifeSE; T.ShuffleMeanPct+T.ShuffleJackknifeSE]);
for d = 1:numel(result.dimensions)
    ax = nexttile(layout);
    S = T(T.CSUS==result.divisions(b) & T.Latents==result.dimensions(d),:);
    y = [S.RealMeanPct S.ShuffleMeanPct];
    se = [S.RealJackknifeSE S.ShuffleJackknifeSE];
    h = bar(ax,y,'grouped'); hold(ax,'on');
    h(1).FaceColor = [.32 .38 .66];
    h(2).FaceColor = [.73 .76 .86];
    for k = 1:2
        errorbar(ax,h(k).XEndPoints,y(:,k),se(:,k),'k.','LineWidth',1);
    end
    set(ax,'XTick',1:height(S),'XTickLabel',S.Comparison);
    xtickangle(ax,45);
    ylim(ax,[0 yMax]);
    if d==1
        ylabel(ax,'Consistency (%)');
        legend(ax,h,{'Actual','Held-out time shuffle'},'Location','best');
    end
    title(ax,sprintf('%d latents',result.dimensions(d)));
end
title(layout,sprintf('%s   CSUS%d across-rat consistency by session pair',panel,result.divisions(b)));
end

function axs = drawConsistency(layout,result)
T = result.stats.consistency.summary;
axs = gobjects(numel(result.divisions),1);
yMax = 1.05*max([T.WithinMeanPct+T.WithinSEM; T.AcrossMeanPct+T.AcrossJackknifeSE]);
for b = 1:numel(result.divisions)
    ax = nexttile(layout,2*b-1);
    axs(b) = ax;
    S = T(T.CSUS==result.divisions(b),:);
    y = [S.WithinMeanPct S.AcrossMeanPct];
    se = [S.WithinSEM S.AcrossJackknifeSE];
    h = bar(ax,y,'grouped'); hold(ax,'on');
    h(1).FaceColor = [.32 .38 .66];
    h(2).FaceColor = [.78 .28 .32];
    for k = 1:2
        errorbar(ax,h(k).XEndPoints,y(:,k),se(:,k),'k.','LineWidth',1);
    end
    set(ax,'XTick',1:height(S),'XTickLabel',string(S.Latents)+" latents");
    ylim(ax,[0 yMax]);
    ylabel(ax,'Consistency (%)');
    if b==1
        title(ax,sprintf('c   A vs B consistency | CSUS%d',result.divisions(b)));
        legend(ax,h,{'Within rat','Across rats'},'Location','best');
    else
        title(ax,sprintf('CSUS%d',result.divisions(b)));
    end
end
end

function drawGeometry(ax,result)
hold(ax,'on'); xline(ax,0,'--','Color',[.4 .4 .4]);
G = result.stats.geometry;
S = G.summary;
for f = 1:height(S)
    [density,x] = ksdensity(G.nullMean(:,f),'NumPoints',200);
    width = .30*density/max(density);
    fill(ax,[x fliplr(x)],[f+width f-fliplr(width)],[.78 .78 .78],'EdgeColor','none');
    plot(ax,[S.PlotLow(f) S.PlotHigh(f)],[f f],'k-','LineWidth',1.2);
    plot(ax,S.MeanR(f),f,'ko','MarkerFaceColor','k','MarkerSize',6);
    text(ax,S.MeanR(f),f-.22,sprintf('p = %.4g',S.P(f)),'HorizontalAlignment','center');
end
set(ax,'YDir','reverse','YTick',1:height(S),'YTickLabel',S.Comparison);
ylim(ax,[.45 height(S)+.55]); xlim(ax,[-1 1]); box(ax,'off');
xlabel(ax,'Geometry preservation (Spearman r)');
title(ax,sprintf('d   Cross-rat CSUS5 geometry, %d latents',result.geometryDimension));
end

function [z,labels,loss] = readFit(path)
assert(isfile(path),'Missing saved Figure 4 fit: %s',path);
scratch = tempname;
mkdir(scratch);
cleanup = onCleanup(@() rmdir(scratch,'s'));
unzip(char(path),scratch);
z = readNumericNPY(fullfile(scratch,'embedding_test.npy'));
labels = readNumericNPY(fullfile(scratch,'labels_test.npy'));
loss = readNumericNPY(fullfile(scratch,'loss.npy'));
end

function values = readNumericNPY(file)
% Numeric NPY reader for saved float embeddings/labels; no eval of headers.
fid = fopen(file,'r','ieee-le');
assert(fid~=-1,'Cannot open array: %s',file);
cleanup = onCleanup(@() fclose(fid));
magic = fread(fid,6,'*uint8')';
assert(isequal(magic,uint8([147 double('NUMPY')])),'Invalid NPY file: %s',file);
version = fread(fid,2,'*uint8');
assert(numel(version)==2 && ismember(version(1),[1 2 3]),'Unsupported NPY version: %s',file);
if version(1)==1
    headerLength = fread(fid,1,'uint16');
else
    headerLength = fread(fid,1,'uint32');
end
assert(~isempty(headerLength),'Missing NPY header: %s',file);
header = fread(fid,headerLength,'*char')';
dtype = regexp(header,'''descr''\s*:\s*''([^'']+)''','tokens','once');
shape = regexp(header,'''shape''\s*:\s*\([^)]*\)','match','once');
order = regexp(header,'''fortran_order''\s*:\s*(True|False)','tokens','once');
assert(~isempty(dtype) && ~isempty(shape) && ~isempty(order),'Unsupported NPY header: %s',file);
sizes = str2double(regexp(shape,'\d+','match'));
assert(numel(sizes)<=2,'Expected a scalar, vector, or matrix: %s',file);
format = dtype{1};
assert(numel(format)>=3 && ismember(format(1),'<>=|'),'Unsupported NPY dtype: %s',format);
switch format(2:end)
    case 'f4', precision = 'single';
    case 'f8', precision = 'double';
    case 'i4', precision = 'int32';
    case 'i8', precision = 'int64';
    otherwise, error('Unsupported numeric NPY dtype %s in %s',format,file);
end
machine = 'ieee-le';
if format(1)=='>', machine = 'ieee-be'; end
if format(1)=='=', machine = 'native'; end
values = fread(fid,prod(sizes),[precision '=>double'],0,machine);
assert(numel(values)==prod(sizes),'Truncated array: %s',file);
if numel(sizes)==2
    if strcmp(order{1},'True')
        values = reshape(values,sizes);
    else
        values = reshape(values,fliplr(sizes)).';
    end
end
end
