function smoke_fig4_pca
% Synthetic validation only; these are not experimental results.
rng(7);
y = repmat((1:5)',30,1); trial = repelem((1:30)',5);
theta = 2*pi*y/5; signal = [cos(theta),sin(theta)];
for i=1:2
    r(i).rat = "synthetic"+i; r(i).session = "A";
    r(i).X = signal*randn(2,8)+0.03*randn(150,8);
    r(i).Z = signal+0.02*randn(150,2);
    r(i).y = y; r(i).trialId = trial;
    r(i).embeddingFitIdx = (1:150)';
end
q.source=1; q.target=2; q.run=1; q.split=1;
q.sourceAlign=find(trial<=10); q.targetAlign=q.sourceAlign;
q.sourceDecode=find(trial>10); q.targetTest=q.sourceDecode;
out=tempname; mkdir(out);
[a,b]=fig4_pca_compare(r,q,out);
assert(height(b)==1 && a.PCAAccuracy>0.9 && a.LDAAccuracy>0.9 && a.CEBRAAccuracy>0.9);
assert(a.TargetEvaluationTrialsSeenDuringEmbeddingFit);
q.targetTest=[q.targetTest;1];
failed=false;
try, fig4_pca_compare(r,q,out); catch, failed=true; end
assert(failed,'Overlapping trials were not rejected.');
fprintf('Synthetic accuracy and trial-overlap checks passed. Output: %s\n',out);
end
