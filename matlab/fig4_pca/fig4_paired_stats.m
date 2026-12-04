function stats = fig4_paired_stats(pairs,mode,includeDiagonal)
% LEGACY pair-level analysis; not used by the revised animal-level pipeline.
% Ordinary paired two-sided t-tests across ordered cross-rat pairs.
% Pooled mode first averages session comparisons within each ordered pair.
% Unadjusted p-values match the original Fig. 4 testing convention.
% Pairs share animals: the independent-pair assumption is a limitation.
% No files written; no jackknife calculations.
if nargin<2, mode='pooled'; end
if nargin<3, includeDiagonal=false; end
validateattributes(includeDiagonal,{'logical'},{'scalar'});
mode=validatestring(mode,{'pooled','separate'});
pairs=fig4_normalize_sessions(pairs);
if strcmp(mode,'pooled')
    pairs=fig4_pool_sessions(pairs,includeDiagonal); combos=["pooled","pooled"];
else
    combos=["An","An";"An","B1";"B1","B1"];
end
assert(numel(unique(pairs.Dimensions))==1,'Select one dimensionality.');
methods=["CEBRA","PCA";"CEBRA","LDA";"LDA","PCA"];
source=string(pairs.SourceRat); target=string(pairs.TargetRat);
rats=unique([source;target]); n=numel(rats);
rows=cell(3*size(combos,1),12); row=0;
for c=1:size(combos,1)
    use=(includeDiagonal | source~=target) & string(pairs.SourceSession)==combos(c,1) & ...
        string(pairs.TargetSession)==combos(c,2);
    s=source(use); t=target(use);
    expected=n*(n-1)+double(includeDiagonal)*n;
    assert(numel(s)==expected && size(unique([s,t],'rows'),1)==expected, ...
        'Expected %d unique ordered pairs per comparison (includeDiagonal=%d). Missing diagonal controls cannot be reconstructed.',expected,includeDiagonal);
    for m=1:3
        a=pairs.(char("mean_mean_"+methods(m,1)+"Accuracy"));
        b=pairs.(char("mean_mean_"+methods(m,2)+"Accuracy"));
        a=100*a(use); b=100*b(use);
        assert(all(isfinite(a) & isfinite(b)),'All paired accuracies must be finite.');
        [~,p,ci,test]=ttest(a,b,'Tail','both','Alpha',0.05);
        row=row+1;
        rows(row,:)={combos(c,1),combos(c,2),methods(m,1),methods(m,2), ...
            numel(a),mean(a-b),std(a-b,0)/sqrt(numel(a)), ...
            ci(1),ci(2),test.tstat,test.df,p};
    end
end
stats=cell2table(rows,'VariableNames',{'SourceSession','TargetSession', ...
    'Method1','Method2','NOrderedPairs','Difference_pp','DifferenceSEM_pp', ...
    'CI95Low_pp','CI95High_pp','T','DF','PValue'});
stats.Reject05=stats.PValue<.05;
stats.IncludeDiagonal=repmat(includeDiagonal,height(stats),1);
fprintf('\nPaired two-sided t-tests across ordered rat pairs; unadjusted p-values.\n');
fprintf('Include same-rat diagonals: %d.\n',includeDiagonal);
fprintf('Pooled mode averages the three session comparisons within each pair first.\n');
fprintf('Pairs share animals; this analysis assumes independent pair differences.\n');
disp(stats);
end
