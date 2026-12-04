function [effects,animals,leaveOneOut,diagonals] = fig4_animal_analysis(pairs,mode,showDiagonals)
% Animal summaries and paired delete-one-animal uncertainty; no file writes.
% Input is the pair table after averaging model runs and trial splits.
% Target-animal averages are DESCRIPTIVE: they share training animals.
% Inference removes each animal in BOTH roles; df=nAnimals-1 t intervals
% remain approximate. No pair-level t-tests, p-values or significance flags.
% Intervals are pointwise 95%, not simultaneous across all comparisons.
if nargin<2, mode='all'; end
if nargin<3, showDiagonals=false; end
mode=validatestring(mode,{'all','separate','pooled'});
validateattributes(showDiagonals,{'logical'},{'scalar'});
pairs=fig4_normalize_sessions(pairs);
cols={'SourceRat','TargetRat','SourceSession','TargetSession','Dimensions', ...
    'mean_mean_PCAAccuracy','mean_mean_LDAAccuracy','mean_mean_CEBRAAccuracy'};
assert(all(ismember(cols,pairs.Properties.VariableNames)), ...
    'Supply the PCA/LDA/CEBRA pairs table, with runs and splits already averaged.');
assert(numel(unique(pairs.Dimensions))==1,'Select one embedding dimensionality.');
p=pairs(:,cols);
combos=["An","An";"An","B1";"B1","B1"];
if ~strcmp(mode,'separate')
    pooled=fig4_pool_sessions(pairs,showDiagonals);
    if strcmp(mode,'pooled')
        p=pooled; combos=["pooled","pooled"];
    else
        p=[p;pooled]; combos=[combos;"pooled","pooled"];
    end
end
source=string(p.SourceRat); target=string(p.TargetRat);
rats=unique([source;target]); n=numel(rats); nc=size(combos,1);
assert(n>=4,'Animal-deletion summaries require at least four animals.');
assert(exist('tinv','file')~=0,'Statistics and Machine Learning Toolbox is required for tinv.');
methods=["PCA","LDA","CEBRA"]; contrasts=[3,1;3,2;2,1];
animalRows=cell(nc*n*3,7); effectRows=cell(nc*3,13);
looRows=cell(nc*3*n,6); diagRows=cell(0,5);
ai=0; ei=0; li=0;
for c=1:nc
    session=string(p.SourceSession)==combos(c,1) & string(p.TargetSession)==combos(c,2);
    use=session & source~=target; s=source(use); t=target(use);
    assert(numel(s)==n*(n-1) && size(unique([s,t],'rows'),1)==n*(n-1), ...
        'Expected one row per ordered cross-rat pair for %s -> %s.',combos(c,1),combos(c,2));
    accuracy=zeros(numel(s),3);
    for m=1:3
        allAccuracy=p.(char("mean_mean_"+methods(m)+"Accuracy"));
        accuracy(:,m)=allAccuracy(use);
        assert(all(isfinite(accuracy(:,m)) & accuracy(:,m)>=0 & accuracy(:,m)<=1));
        for r=1:n
            targetRows=t==rats(r); assert(sum(targetRows)==n-1);
            ai=ai+1;
            animalRows(ai,:)={combos(c,1),combos(c,2),rats(r),methods(m), ...
                mean(accuracy(targetRows,m)),n-1,n};
        end
        if showDiagonals
            for r=1:n
                d=session & source==rats(r) & target==rats(r);
                assert(sum(d)==1,'Missing/duplicate diagonal control for %s, %s -> %s.', ...
                    rats(r),combos(c,1),combos(c,2));
                value=allAccuracy(d); assert(isfinite(value) && value>=0 && value<=1);
                diagRows(end+1,:)={combos(c,1),combos(c,2),rats(r),methods(m),value}; %#ok<AGROW>
            end
        end
    end
    for k=1:3
        m=contrasts(k,:); difference=100*(accuracy(:,m(1))-accuracy(:,m(2)));
        estimate=mean(difference); omitted=zeros(n,1);
        for r=1:n
            keep=s~=rats(r) & t~=rats(r);
            assert(sum(keep)==(n-1)*(n-2));
            omitted(r)=mean(difference(keep));
            li=li+1;
            looRows(li,:)={combos(c,1),combos(c,2),methods(m(1)),methods(m(2)),rats(r),omitted(r)};
        end
        se=sqrt((n-1)/n*sum((omitted-mean(omitted)).^2));
        if se<=eps(max(1,abs(estimate)))
            low=NaN; high=NaN;
        else
            halfWidth=tinv(.975,n-1)*se; low=estimate-halfWidth; high=estimate+halfWidth;
        end
        ei=ei+1;
        effectRows(ei,:)={combos(c,1),combos(c,2),methods(m(1)),methods(m(2)), ...
            n,numel(difference),estimate,se,low,high,n-1,min(omitted),max(omitted)};
    end
end
animals=cell2table(animalRows,'VariableNames',{'SourceSession','TargetSession', ...
    'TargetRat','Method','MeanAccuracy','NSourceRats','NAnimals'});
effects=cell2table(effectRows,'VariableNames',{'SourceSession','TargetSession', ...
    'Method1','Method2','NAnimals','NOrderedPairs','Difference_pp','JackknifeSE_pp', ...
    'ApproxCI95Low_pp','ApproxCI95High_pp','DF','LeaveOneOutMin_pp','LeaveOneOutMax_pp'});
leaveOneOut=cell2table(looRows,'VariableNames',{'SourceSession','TargetSession', ...
    'Method1','Method2','OmittedRat','Difference_pp'});
diagonals=cell2table(diagRows,'VariableNames', ...
    {'SourceSession','TargetSession','Rat','Method','Accuracy'});
fprintf('\nBiological sample: %d animals. Diagonal controls excluded from cross-rat effects.\n',n);
fprintf('Animal points average over other source rats and are descriptive, not independent observations.\n');
fprintf('95%% intervals: approximate delete-one-animal jackknife, removing BOTH source and target roles.\n');
fprintf('Pointwise intervals, not multiple-comparison adjusted; interpret cautiously with a small cohort.\n');
fprintf('These intervals concern the supplied recordings/models, not independent replication of model runs.\n');
disp(effects);
end
