function pooled = fig4_pool_sessions(pairs,includeDiagonal)
% Equal average of An-An, An-B1 and B1-B1 within each ordered rat pair.
% No pooling of splits as independent observations. No file writes.
if nargin<2, includeDiagonal=false; end
validateattributes(includeDiagonal,{'logical'},{'scalar'});
pairs=fig4_normalize_sessions(pairs);
cols={'SourceRat','TargetRat','SourceSession','TargetSession','Dimensions', ...
    'mean_mean_PCAAccuracy','mean_mean_LDAAccuracy','mean_mean_CEBRAAccuracy'};
assert(istable(pairs) && all(ismember(cols,pairs.Properties.VariableNames)));
assert(numel(unique(pairs.Dimensions))==1,'Select one dimensionality.');
s=string(pairs.SourceRat); t=string(pairs.TargetRat);
ss=string(pairs.SourceSession); ts=string(pairs.TargetSession);
combos=["An","An";"An","B1";"B1","B1"];
keep=includeDiagonal | s~=t;
keys=unique([s(keep),t(keep)],'rows');
rows=cell(size(keys,1),8);
for i=1:size(keys,1)
    accuracy=zeros(3,3);
    for c=1:3
        use=s==keys(i,1) & t==keys(i,2) & ss==combos(c,1) & ts==combos(c,2);
        assert(sum(use)==1, ...
            'Expected one row for %s -> %s, %s -> %s; found %d.', ...
            char(keys(i,1)),char(keys(i,2)),char(combos(c,1)),char(combos(c,2)),sum(use));
        accuracy(c,:)=[pairs.mean_mean_PCAAccuracy(use), ...
            pairs.mean_mean_LDAAccuracy(use),pairs.mean_mean_CEBRAAccuracy(use)];
    end
    assert(all(isfinite(accuracy),'all'));
    a=mean(accuracy,1);
    rows(i,:)={keys(i,1),keys(i,2),"pooled","pooled", ...
        pairs.Dimensions(1),a(1),a(2),a(3)};
end
pooled=cell2table(rows,'VariableNames',cols);
end
