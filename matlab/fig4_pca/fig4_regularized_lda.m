function [z,model] = fig4_regularized_lda(x,y,fitIdx,d,shrinkage)
% Supervised Fisher LDA embedding with fixed spherical covariance shrinkage.
% Fit exclusively on fitIdx, then project all x rows. No classifier is fit.
% Sw_regularized = (1-shrinkage)*Sw + shrinkage*trace(Sw)/p*eye(p).
% Default shrinkage 0.1 is prespecified, not selected on decoding accuracy.
if nargin<5, shrinkage=0.1; end
validateattributes(shrinkage,{'numeric'},{'scalar','real','finite','>',0,'<=',1});
validateattributes(d,{'numeric'},{'scalar','integer','positive'});
assert(ismatrix(x) && isnumeric(x) && all(isfinite(x),'all'));
assert(iscolumn(y) && numel(y)==size(x,1) && all(isfinite(y)));
validateattributes(fitIdx,{'numeric'},{'vector','integer','positive','<=',size(x,1)});
assert(~isempty(fitIdx) && numel(unique(fitIdx))==numel(fitIdx));
fit=x(fitIdx,:); labels=y(fitIdx); classes=unique(labels);
[n,p]=size(fit); k=numel(classes);
assert(k>=2 && d<=min(k-1,p), ...
    'LDA requires at least d+1 classes and d neural features.');
assert(n>k,'Too few fitting samples to estimate within-class covariance.');
mu=mean(fit,1); classMeans=zeros(k,p); counts=zeros(k,1);
residual=zeros(n,p);
for c=1:k
    use=labels==classes(c); counts(c)=sum(use);
    assert(counts(c)>=2,'Each LDA fitting class needs at least two samples.');
    classMeans(c,:)=mean(fit(use,:),1);
    residual(use,:)=fit(use,:)-classMeans(c,:);
end
sw=(residual'*residual)/(n-k);
varianceScale=trace(sw)/p;
assert(isfinite(varianceScale) && varianceScale>0, ...
    'LDA requires positive within-class variance.');
regularized=(1-shrinkage)*sw+shrinkage*varianceScale*eye(p);
[lower,flag]=chol((regularized+regularized')/2,'lower');
assert(flag==0,'Regularized LDA covariance is not positive definite.');
% Whiten between-class mean differences, then find Fisher directions.
% The small k-by-p SVD avoids a p-by-p generalized eigenvalue decomposition.
between=sqrt(counts/n).*(classMeans-mu);
whitened=between/lower';
[~,singular,v]=svd(whitened,'econ');
values=diag(singular); tol=max(size(whitened))*eps(max(values));
discriminantRank=sum(values>tol);
assert(discriminantRank>=d, ...
    'Fewer than d nonzero discriminant directions; reduce dimensions.');
projection=lower'\v(:,1:d);
% Fix otherwise arbitrary SVD signs for reproducible stored loadings.
for c=1:d
    [~,idx]=max(abs(projection(:,c)));
    if projection(idx,c)<0, projection(:,c)=-projection(:,c); end
end
z=(x-mu)*projection;
model=struct('mean',mu,'projection',projection,'classes',classes, ...
    'classMeans',classMeans,'classCounts',counts,'shrinkage',shrinkage, ...
    'covarianceTarget','trace(Sw)/p * identity','varianceScale',varianceScale, ...
    'discriminantRank',discriminantRank,'eigenvalues',values(1:d).^2, ...
    'fitIdx',fitIdx(:));
end
