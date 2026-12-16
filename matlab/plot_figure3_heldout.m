function result = plot_figure3_heldout(dataRoot, geometryDimension)
%PLOT_FIGURE3_HELDOUT Import results and display Figure 3 panels a, b, and c.
%   result = plot_figure3_heldout;
%   result = plot_figure3_heldout('/Users/Hannah/Programming/data_eyeblink', 5);
%
% No clear/clearvars, close all, workspace assignment, or file export.
% Requires Statistics and Machine Learning Toolbox; no Python dependency.
% NPZ arrays are extracted into a private temporary folder and read natively.
% All imports, figure handles, per-rat values, and geometry nulls are returned.
% The Command Window report is also returned in result.stats. To print it
% again from an existing result without regenerating figures, use
%   stats = report_figure3_heldout(result);
%
% a: Consistency averaged over directions and 2000 whole-trial pairings,
%    then equal-weight rat mean +/- SEM. Pale bars: shuffled-neural controls.
% b: real (lower triangle) and shuffled (upper triangle) pair means across rats.
% c: CSUS5 A(n) versus B(1), five held-out bin centroids per session, at the
%    requested latent dimension (default 5; the saved fits have 2, 5, 10).
%    Uses ALL 20 real repeats, not the loss-selected models used in a/b.
%    Z-score each centroid coordinate across bins, correlate upper-triangle
%    Euclidean distance vectors with Spearman rho. This follows the existing
%    compute_matrix_rsa_shuffle_null_stats.py geometry/null definition.
%    Gray: 5000 means of independently sampled nonidentity bin permutations
%    across repeats. Dot/line: repeat mean and t-based 95%% CI. P is one-sided,
%    unadjusted across rats. Repeat CI describes model variability, not an
%    independent-animal population CI. No model fitting is performed.
%
% rats use the standard
% consistency_heldout_CSUS* folders. All included results must be randomized
% 50/50 splits of complete trials.
% Missing files are reported, never substituted from another protocol.

if nargin < 1 || isempty(dataRoot)
    dataRoot = '/Users/Hannah/Programming/data_eyeblink';
end
if nargin < 2, geometryDimension = 5; end
assert(ismember(geometryDimension,[2 5 10]), 'Choose geometry dimension 2, 5, or 10.');
ratIDs = ["0222","0307","0313","0314","0816"];
ratFolders = ["rat0222","rat0307","rat0313","rat314","rat0816"];
prefix = ["consistency_heldout_CSUS","consistency_heldout_CSUS", ...
          "consistency_heldout_CSUS","consistency_heldout_CSUS","consistency_heldout_CSUS"];
outputSuffix = ["","","","",""];
protocol = repmat("random50",1,5);
divisions = [2 5]; dimensions = [2 5 10];
sessionNames = {'A(n-1)','A(n)','B(1)','B(2)'};
categoryNames = {'All pairs','A vs B','B(1) vs B(2)','A(n) vs A(n-1)'};
colors = [0.35 0.35 0.61; 0.94 0.78 0.25; 0.81 0.30 0.34];
% Dimensions: rat, division, latent dimension, category, control.
values = nan(5,2,3,4,2);
matrices = nan(4,4,5,2,3);
shuffledMatrices = nan(size(matrices));
folders = strings(5,2); files = strings(5,2); tables = cell(5,2);
nTrialPairings = 2000;
pairingStream = RandStream('mt19937ar','Seed',9872665);

controls = ["real","shuffled"];
for r = 1:5
    for b = 1:2
        folders(r,b) = fullfile(dataRoot,ratFolders(r),'cebra_variables', ...
            prefix(r)+divisions(b)+outputSuffix(r));
        matches = dir(fullfile(folders(r,b),sprintf('consistency_results_heldout_set%s_div%d*.csv',ratIDs(r),divisions(b))));
        if isempty(matches)
            warning('Figure3:MissingResults','Missing rat%s CSUS%d: %s',ratIDs(r),divisions(b),folders(r,b));
            continue
        end
        assert(numel(matches)==1,'Multiple result CSVs in %s; choose the intended run explicitly.',folders(r,b));
        files(r,b) = fullfile(matches.folder,matches.name);
        T = readtable(files(r,b),'TextType','string');
        required = {'dimension','divisions','control','selected_runs','heldout_trials'};
        assert(all(ismember(required,T.Properties.VariableNames)), 'Unexpected CSV schema: %s',files(r,b));
        assert(all(T.divisions==divisions(b)), 'Wrong binning in %s',files(r,b));
        tables{r,b} = T;
        trialCounts = jsondecode(char(T.heldout_trials(1)));
        assert(numel(trialCounts)==4 && all(trialCounts>0), 'Invalid trial counts in %s',files(r,b));
        % Match the original truncation to the shortest of the four sessions.
        nTrials = min(trialCounts);
        pairs = nchoosek(1:4,2);
        pairingRows = cell(size(pairs,1),1);
        for k = 1:size(pairs,1)
            [~,order] = sort(rand(pairingStream,nTrials,nTrialPairings),1);
            % Each column permutes complete ten-frame trials in the second session.
            pairingRows{k} = reshape((1:10)' + 10*(reshape(order,1,[])-1),[],nTrialPairings);
        end
        for d = 1:3
            for control = 1:2
                S = T(T.dimension==dimensions(d) & T.control==controls(control),:);
                runs = unique(S.selected_runs);
                assert(isscalar(runs),'Expected one selected run list per condition in %s',files(r,b));
                M = pairedTrialMatrix(folders(r,b),dimensions(d),controls(control), ...
                    jsondecode(char(runs)),trialCounts,pairs,pairingRows);
                values(r,b,d,:,control) = [mean(M(triu(true(4),1))), ...
                    mean(reshape(M(1:2,3:4),[],1)), M(3,4), M(1,2)];
                if control==1
                    matrices(:,:,r,b,d) = M;
                else
                    shuffledMatrices(:,:,r,b,d) = M;
                end
            end
        end
    end
end
% Use the same animals for both binning panels; do not silently change n.
include = all(files~="",2);
assert(any(include),'No rat has both CSUS2 and CSUS5 results.');
ratCaption = strjoin("rat"+ratIDs(include),', ');
result = struct;
result.provenance = table(ratIDs',ratFolders',protocol',files(:,1),files(:,2),include, ...
    'VariableNames',{'Rat','Folder','Protocol','CSUS2CSV','CSUS5CSV','IncludedAB'});
result.tables = tables; result.consistencyPercent = values;
result.pairMatricesPercent = matrices;
result.shuffledPairMatricesPercent = shuffledMatrices;
result.dimensions = dimensions; result.categories = categoryNames;
result.geometryDimension = geometryDimension;
result.nTrialPairings = nTrialPairings;

%% Panel a: paired real/control bars in each latent-dimension row.
result.figureA = figure('Color','w','Name','Figure 3a — held-out consistency','Position',[80 100 1250 620]);
layout = tiledlayout(result.figureA,5,2,'TileSpacing','compact','Padding','compact');
for b = 1:2
    ax = nexttile(layout,b); drawTimeline(ax,divisions(b));
    ax = nexttile(layout,b+2,[4 1]); hold(ax,'on');
    for d = 1:3
        for k = 1:4
            for control = 1:2
                v = values(include,b,d,k,control);
                mu = mean(v); se = NaN;
                if numel(v)>1, se = std(v)/sqrt(numel(v)); end
                x = k + (control-1.5)*0.35;
                color = colors(d,:);
                if control==2, color = 0.72+0.28*color; end
                cuboid(ax,x,d,mu,0.30,0.65,color);
                if isfinite(se)
                    plot3(ax,[x x],[d d],[mu-se mu+se],'k-','LineWidth',1);
                end
            end
        end
    end
    set(ax,'XTick',1:4,'XTickLabel',categoryNames,'YTick',1:3, ...
        'YTickLabel',string(dimensions),'FontName','Arial','FontSize',10);
    xlim(ax,[.5 4.5]); ylim(ax,[.5 3.5]); view(ax,[-35 24]); grid(ax,'on');
    ylabel(ax,'Latent dimensions'); zlabel(ax,'Consistency (%)');
    title(ax,sprintf('CSUS%d: real (solid), shuffled (pale)',divisions(b)));
end
title(layout,sprintf('a   Held-out consistency averaged over trial pairings, mean +/- SEM\nn = %d rats (%s)',sum(include),ratCaption));

%% Panel b: one paired score per condition, averaged over directions and rats.
result.figureB = figure('Color','w','Name','Figure 3b — pair consistency','Position',[130 130 1050 650]);
layout = tiledlayout(result.figureB,2,3,'TileSpacing','compact');
blue = [linspace(1,.08,256)' linspace(1,.20,256)' linspace(1,.42,256)'];
lower = tril(true(4),-1);
upper = triu(true(4),1);
realMeans = mean(matrices(:,:,include,:,:),3);
shuffledMeans = mean(shuffledMatrices(:,:,include,:,:),3);
colorMax = max([realMeans(:);shuffledMeans(:)],[],'omitnan');
if colorMax<=0, colorMax = 1; end
for b = 1:2
    for d = 1:3
        ax = nexttile(layout);
        M = realMeans(:,:,1,b,d);
        S = shuffledMeans(:,:,1,b,d);
        M(upper) = S(upper);
        h = imagesc(ax,M,[0 colorMax]); h.AlphaData = lower | upper;
        colormap(ax,blue); axis(ax,'image');
        set(ax,'XTick',1:4,'YTick',1:4,'XTickLabel',sessionNames,'YTickLabel',sessionNames,'TickLength',[0 0]);
        [rows,cols] = find(lower | upper);
        for k = 1:numel(rows)
            score = M(rows(k),cols(k));
            color = 'k'; if score>0.55*colorMax, color='w'; end
            text(ax,cols(k),rows(k),sprintf('%.1f',score),'Color',color,'HorizontalAlignment','center');
        end
        title(ax,sprintf('CSUS%d — %d latents',divisions(b),dimensions(d)));
    end
end
cb = colorbar(ax); cb.Layout.Tile = 'east'; cb.Label.String = 'Consistency (%)';
cb.Ticks = linspace(0,colorMax,5);
title(layout,sprintf('b   Pairing-averaged consistency, real (lower) and shuffled (upper), n = %d rats',sum(include)));

%% Panel c: new held-out geometry, imported directly from saved NPZ files.
% Only numeric NPY arrays are read; no Python or pickle execution.
stream = RandStream('mt19937ar','Seed',0); % Does not change MATLAB's global RNG.
geometry = cell(5,1);
for r = 1:5
    if files(r,2)=="", continue; end
    geometry{r} = geometryStats(folders(r,2),geometryDimension,stream);
end
result.geometry = geometry;
result.figureC = figure('Color','w','Name','Figure 3c — held-out geometry','Position',[180 160 770 480]);
ax = axes(result.figureC); hold(ax,'on'); xline(ax,0,'--','Color',[.4 .4 .4]);
for r = 1:5
    g = geometry{r};
    if isempty(g)
        text(ax,0,r,'CSUS5 results missing','Color',[.5 .5 .5]); continue
    end
    [density,x] = ksdensity(g.nullMean,'NumPoints',200);
    width = .32*density/max(density);
    fill(ax,[x fliplr(x)],[r+width r-fliplr(width)],[.78 .78 .78],'EdgeColor','none');
    plot(ax,g.ci95,[r r],'k-','LineWidth',1.2);
    plot(ax,g.mean,r,'ko','MarkerFaceColor','k','MarkerSize',6);
    text(ax,g.mean,r-.22,sprintf('p = %.4g',g.p),'HorizontalAlignment','center','FontSize',9);
end
set(ax,'YDir','reverse','YTick',1:5,'YTickLabel',"Rat "+(1:5)+" ("+ratIDs+")",'FontName','Arial');
ylim(ax,[.4 5.6]); xlim(ax,[-1 1]); box(ax,'off');
xlabel(ax,'Geometry preservation (Spearman r)');
title(ax,sprintf('c   Held-out A(n) vs B(1), CSUS5, %d latents\nMean and 95%% CI across 20 model repeats; unadjusted permutation p',geometryDimension));
disp(result.provenance);
result.stats = report_figure3_heldout(result);
end

function M = pairedTrialMatrix(folder,dimension,control,runs,trialCounts,pairs,pairingRows)
assert(numel(runs)==4,'Expected four selected model runs in %s',folder);
nFrames = 10*min(trialCounts);
unit = cell(4,1);
basis = cell(4,1);
for s = 1:4
    if isfolder(fullfile(folder,'fit_cache'))
        file = fullfile(folder,'fit_cache',sprintf('dim%d_run%d_session%d_%s.npz',dimension,runs(s),s-1,control));
    else
        file = fullfile(folder,'heldout_embeddings',sprintf('dim%d_run%03d_%s_session%d.npz',dimension,runs(s),control,s-1));
    end
    X = readEmbedding(file,false);
    assert(isequal(size(X),[10*trialCounts(s),dimension]),'Unexpected embedding shape in %s',file);
    X = X(1:nFrames,:);
    X = X - mean(X,1);
    scale = vecnorm(X,2,1);
    assert(all(isfinite(X(:))) && all(scale>0),'Invalid or constant embedding coordinate in %s',file);
    unit{s} = X./scale;
    basis{s} = orth(X);
end

% CEBRA fits linear regression with an intercept and averages R^2 over
% target coordinates. After centering and scaling the targets, R^2 is the
% squared projection onto the centered predictors' column space.
M = nan(4);
for k = 1:size(pairs,1)
    a = pairs(k,1); b = pairs(k,2);
    rows = pairingRows{k};
    nDraws = size(rows,2);
    permutedTarget = reshape(unit{b}(rows(:),:),nFrames,nDraws,dimension);
    permutedTarget = permute(permutedTarget,[1 3 2]);
    forward = pagemtimes(basis{a}',permutedTarget);
    permutedBasis = reshape(basis{b}(rows(:),:),nFrames,nDraws,[]);
    permutedBasis = permute(permutedBasis,[3 1 2]);
    reverse = pagemtimes(permutedBasis,unit{a});
    M(a,b) = 50*(sum(forward(:).^2) + sum(reverse(:).^2))/(nDraws*dimension);
    M(b,a) = M(a,b);
end
end

function g = geometryStats(folder,dimension,stream)
realScores = nan(20,1);
permutations = perms(1:5);
permutations(all(permutations==(1:5),2),:) = [];
nullByRun = nan(20,size(permutations,1));
for run = 0:19
    centroids = cell(1,2);
    for s = 1:2
        session = s; % Zero-based sessions 1=A(n), 2=B(1).
        if isfolder(fullfile(folder,'fit_cache'))
            file = fullfile(folder,'fit_cache',sprintf('dim%d_run%d_session%d_real.npz',dimension,run,session));
            [z,labels] = readEmbedding(file,false);
            % MIT producer retains complete ordered trials, ten frames each.
            assert(mod(size(z,1),10)==0,'Expected complete ten-frame trials in %s',file);
            labels = repmat(repelem((1:5)',2),size(z,1)/10,1);
        else
            file = fullfile(folder,'heldout_embeddings',sprintf('dim%d_run%03d_real_session%d.npz',dimension,run,session));
            [z,labels] = readEmbedding(file,true);
        end
        assert(size(z,2)==dimension && size(z,1)==numel(labels),'Embedding/label shape mismatch: %s',file);
        assert(all(isfinite(z(:))) && all(ismember(labels,1:5)), 'Invalid values in %s',file);
        C = nan(5,dimension);
        for b=1:5
            assert(any(labels==b),'Missing bin %d in %s',b,file);
            C(b,:) = mean(z(labels==b,:),1);
        end
        sigma = std(C,1,1); sigma(sigma==0) = 1;
        centroids{s} = (C-mean(C,1))./sigma;
    end
    a = pdist(centroids{1})'; b = pdist(centroids{2})';
    realScores(run+1) = corr(a,b,'Type','Spearman');
    for p=1:size(permutations,1)
        b = pdist(centroids{2}(permutations(p,:),:))';
        nullByRun(run+1,p) = corr(a,b,'Type','Spearman');
    end
end
assert(all(isfinite(realScores)) && all(isfinite(nullByRun(:))), ...
    'Undefined geometry correlation (constant distances) in %s',folder);
nullMean = zeros(5000,1);
for r=1:20
    indices = randi(stream,size(permutations,1),5000,1);
    nullMean = nullMean + reshape(nullByRun(r,indices),[],1)/20;
end
g = struct('sourceFolder',folder,'realScores',realScores,'nullMean',nullMean, ...
    'mean',mean(realScores),'ci95',mean(realScores)+[-1 1]*tinv(.975,19)*std(realScores)/sqrt(20), ...
    'p',(1+sum(nullMean>=mean(realScores)))/(numel(nullMean)+1));
end

function [z,labels] = readEmbedding(file,needLabels)
assert(isfile(file),'Missing saved fit: %s',file);
scratch = tempname;
mkdir(scratch);
cleanup = onCleanup(@() rmdir(scratch,'s')); % Only this call's temporary copies.
% MATLAB's unzip accepts ZIP archives irrespective of their .npz extension.
unzip(char(file),scratch);
z = readNumericNPY(fullfile(scratch,'embedding.npy'));
labels = [];
if needLabels
    labels = readNumericNPY(fullfile(scratch,'labels.npy')); labels = labels(:);
end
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
shape = regexp(header,'''shape''\s*:\s*\(([^)]*)\)','tokens','once');
order = regexp(header,'''fortran_order''\s*:\s*(True|False)','tokens','once');
assert(~isempty(dtype) && ~isempty(shape) && ~isempty(order),'Unsupported NPY header: %s',file);
sizes = str2double(regexp(shape{1},'\d+','match'));
assert(numel(sizes)>=1 && numel(sizes)<=2,'Expected a vector or matrix: %s',file);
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

function cuboid(ax,x,y,z,w,d,color)
v = [x-w/2 y-d/2 0; x+w/2 y-d/2 0; x+w/2 y+d/2 0; x-w/2 y+d/2 0];
v = [v; v+[0 0 z]];
patch(ax,'Vertices',v,'Faces',[1 2 3 4;5 6 7 8;1 2 6 5;2 3 7 6;3 4 8 7;4 1 5 8], ...
    'FaceColor',color,'EdgeColor',[.2 .2 .2],'LineWidth',.5);
end

function drawTimeline(ax,divisions)
% Schematic ten-bin trial: CS bins 1-2; US bin 7. No time-unit claim.
hold(ax,'on'); palette = [.60 .60 .76;.85 .50 .55]; edges = [0 6 10];
if divisions==5
    palette = [.85 .50 .55;.98 .90 .45;.48 .67 .59;.60 .60 .76;.68 .56 .75];
    edges = 0:2:10;
end
for b=1:divisions
    patch(ax,[edges(b) edges(b+1) edges(b+1) edges(b)],[0 0 1 1],palette(b,:),'EdgeColor','none');
    text(ax,mean(edges(b:b+1)),1.15,string(b),'HorizontalAlignment','center');
end
plot(ax,[0 0 2 2 6 6 7 7 10],[.35 .7 .7 .35 .35 .7 .7 .35 .35],'k-','LineWidth',1.4);
text(ax,1,.1,'CS','HorizontalAlignment','center'); text(ax,4,.1,'trace','HorizontalAlignment','center');
text(ax,6.5,.1,'US','HorizontalAlignment','center');
xlim(ax,[-.2 10.2]); ylim(ax,[-.1 1.5]); axis(ax,'off');
end
