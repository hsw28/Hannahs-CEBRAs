function [results, pairs] = fig4_pca_compare(recordings, jobs, outputDir, C, ldaShrinkage)
% Matched PCA/LDA/CEBRA decoding after task-informed orthogonal alignment.
% See README.txt for the explicit recording and split contracts.
% Requires Optimization Toolbox. No CEBRA training is performed here.
% Pass outputDir=[] to return results without writing any files.
if nargin < 4, C = 1; end
if nargin < 5, ldaShrinkage = 0.1; end
assert(isscalar(C) && isfinite(C) && C > 0);
validateattributes(ldaShrinkage,{'numeric'},{'scalar','real','finite','>',0,'<=',1});
rows = cell(numel(jobs), 17);
% Each recording's embedding-fit rows are fixed across decoder splits.
pcaScores = cell(size(recordings));
ldaScores = cell(size(recordings)); ldaModels = cell(size(recordings));
for i=1:numel(recordings)
    validateRecording(recordings(i));
    pcaScores{i}=projectPCA(recordings(i),size(recordings(i).Z,2));
    r=recordings(i);
    requireClasses(r.y(r.embeddingFitIdx),unique(r.y));
    [ldaScores{i},ldaModels{i}]=fig4_regularized_lda( ...
        r.X,r.y,r.embeddingFitIdx,size(r.Z,2),ldaShrinkage);
end
for j = 1:numel(jobs)
    q = jobs(j); s = recordings(q.source); t = recordings(q.target);
    validateRecording(s); validateRecording(t);
    sa = indices(q.sourceAlign, size(s.X,1));
    sd = indices(q.sourceDecode, size(s.X,1));
    ta = indices(q.targetAlign, size(t.X,1));
    te = indices(q.targetTest, size(t.X,1));
    disjointTrials(s.trialId, sa, sd);
    disjointTrials(t.trialId, ta, te);
    if q.source == q.target
        disjointTrials(s.trialId, sd, te);
        disjointTrials(s.trialId, sa, te);
    end
    d = size(s.Z,2);
    assert(size(t.Z,2) == d, 'Latent dimensions must match.');
    classes = unique(s.y);
    assert(isequal(classes,unique(t.y)), 'Recordings must share epoch classes.');
    for ix = {sa, sd}, requireClasses(s.y(ix{1}), classes); end
    for ix = {ta, te}, requireClasses(t.y(ix{1}), classes); end
    sp = pcaScores{q.source}; tp = pcaScores{q.target};
    scores = zeros(1,3); ranks = zeros(1,3);
    sourceLatents = {sp, ldaScores{q.source}, s.Z};
    targetLatents = {tp, ldaScores{q.target}, t.Z};
    for m = 1:3
        a = normalizeAlignment(sourceLatents{m},sa);
        b = normalizeAlignment(targetLatents{m},ta);
        ac = centroids(a(sa,:),s.y(sa),classes);
        bc = centroids(b(ta,:),t.y(ta),classes);
        am = mean(ac,1); bm = mean(bc,1);
        aa = ac-am; bb = bc-bm;
        ranks(m) = min(rank(aa),rank(bb));
        % Map target into source; reflections allowed, no isotropic scaling.
        [u,~,v] = svd(bb'*aa);
        aligned = (b(te,:)-bm)*(u*v')+am;
        predicted = softmaxPredict(a(sd,:),s.y(sd),aligned,classes,C);
        scores(m) = mean(predicted == t.y(te));
    end
    exposed = any(ismember(t.trialId(t.embeddingFitIdx),t.trialId(te)));
    rows(j,:) = {string(s.rat),string(t.rat),string(s.session), ...
        string(t.session),q.run,q.split,d,scores(1),scores(3), ...
        100*(scores(3)-scores(1)),ranks(1),ranks(3),exposed, ...
        scores(2),ranks(2),100*(scores(3)-scores(2)),100*(scores(2)-scores(1))};
    if mod(j,100)==0, fprintf('Completed %d/%d matched jobs\n',j,numel(jobs)); end
end
results = cell2table(rows,'VariableNames',{'SourceRat','TargetRat', ...
    'SourceSession','TargetSession','Run','Split','Dimensions', ...
    'PCAAccuracy','CEBRAAccuracy','CEBRAMinusPCA_pp','PCARank', ...
    'CEBRARank','TargetEvaluationTrialsSeenDuringEmbeddingFit', ...
    'LDAAccuracy','LDARank','CEBRAMinusLDA_pp','LDAMinusPCA_pp'});
keys = {'SourceRat','TargetRat','SourceSession','TargetSession','Dimensions'};
% Average splits within a run, then runs within an ordered pair.
metrics = {'PCAAccuracy','LDAAccuracy','CEBRAAccuracy', ...
    'CEBRAMinusPCA_pp','CEBRAMinusLDA_pp','LDAMinusPCA_pp'};
perRun = groupsummary(results,[keys,{'Run'}],'mean',metrics);
pairs = groupsummary(perRun,keys,'mean',strcat('mean_',metrics));
if ~isempty(outputDir)
    if ~exist(outputDir,'dir'), mkdir(outputDir); end
    writetable(results,fullfile(outputDir,'split_results.csv'));
    writetable(pairs,fullfile(outputDir,'ordered_pair_results.csv'));
    save(fullfile(outputDir,'analysis.mat'),'results','pairs','jobs','C','ldaShrinkage','ldaModels');
end
if any(results.PCARank < results.Dimensions | results.LDARank < results.Dimensions | results.CEBRARank < results.Dimensions)
    warning('fig4:RankDeficient','Some centroid alignments do not constrain the full latent space; see ranks in results.');
end
end

function validateRecording(r)
assert(isnumeric(r.X) && ismatrix(r.X) && all(isfinite(r.X),'all'));
assert(isnumeric(r.Z) && ismatrix(r.Z) && all(isfinite(r.Z),'all'));
n = size(r.X,1);
assert(size(r.Z,1)==n && iscolumn(r.y) && numel(r.y)==n);
assert(isnumeric(r.y) && all(isfinite(r.y)));
assert(isnumeric(r.trialId) && iscolumn(r.trialId) && numel(r.trialId)==n);
assert(all(isfinite(r.trialId)), 'Supply valid trial IDs for every retained row.');
indices(r.embeddingFitIdx,n);
end

function ix = indices(ix,n)
assert(isnumeric(ix) && isvector(ix) && ~isempty(ix));
ix = ix(:);
assert(all(isfinite(ix) & ix>=1 & ix<=n & ix==fix(ix)));
assert(numel(unique(ix))==numel(ix),'Duplicate sample indices.');
end

function disjointTrials(ids,a,b)
assert(isempty(intersect(ids(a),ids(b))), ...
    'Alignment/training and evaluation sets must not share trials.');
end

function requireClasses(y,classes)
assert(isequal(unique(y),classes),'Every split must contain every epoch class.');
end

function z = projectPCA(r,d)
fit = r.X(r.embeddingFitIdx,:);
mu = mean(fit,1);
centered = fit-mu;
assert(rank(centered)>=d,'Insufficient neural rank for requested PCA dimensions.');
[~,~,v] = svd(centered,'econ');
z = (r.X-mu)*v(:,1:d);
end

function z = normalizeAlignment(x,idx)
mu = mean(x(idx,:),1); sigma = std(x(idx,:),1,1);
sigma(sigma==0) = 1;
z = (x-mu)./sigma;
end

function c = centroids(x,y,classes)
c = zeros(numel(classes),size(x,2));
for k=1:numel(classes), c(k,:) = mean(x(y==classes(k),:),1); end
end

function predicted = softmaxPredict(x,y,test,classes,C)
% Balanced multinomial logistic loss, L2 slopes, unpenalized intercept.
% Sum-weighted objective matches sklearn's C convention (not its solver).
[~,label] = ismember(y,classes); k = numel(classes); n = numel(y);
counts = accumarray(label,1,[k,1]); weights = n./(k*counts(label));
x = [x,ones(n,1)]; p = size(x,2);
opts = optimoptions('fminunc','Algorithm','quasi-newton', ...
    'SpecifyObjectiveGradient',true,'Display','off', ...
    'MaxIterations',1000,'MaxFunctionEvaluations',10000, ...
    'OptimalityTolerance',1e-7);
[beta,~,flag] = fminunc(@objective,zeros(p*k,1),opts);
assert(flag>0,'Logistic regression failed to converge.');
[~,which] = max([test,ones(size(test,1),1)]*reshape(beta,p,k),[],2);
predicted = classes(which);
    function [loss,g] = objective(b)
        b = reshape(b,p,k); logits = x*b;
        logits = logits-max(logits,[],2);
        logp = logits-log(sum(exp(logits),2));
        chosen = sub2ind([n,k],(1:n)',label);
        penalty = b; penalty(end,:) = 0;
        loss = -sum(weights.*logp(chosen))+sum(penalty.^2,'all')/(2*C);
        residual = exp(logp); residual(chosen) = residual(chosen)-1;
        g = x'*(weights.*residual)+penalty/C; g = g(:);
    end
end
