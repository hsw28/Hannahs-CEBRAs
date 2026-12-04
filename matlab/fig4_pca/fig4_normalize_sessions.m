function pairs = fig4_normalize_sessions(pairs)
% Normalize session encodings in Fig. 4 tables without changing accuracy data.
% In this pipeline 0=An and 1=B1. Also accept display labels A(n), B(1).
assert(istable(pairs) && all(ismember({'SourceSession','TargetSession'}, ...
    pairs.Properties.VariableNames)), 'Expected SourceSession and TargetSession columns.');
for name={'SourceSession','TargetSession'}
    label=strtrim(string(pairs.(name{1})));
    key=lower(regexprep(label,'\s+',''));
    label(ismember(key,["0","an","a(n)"]))="An";
    label(ismember(key,["1","b1","b(1)"]))="B1";
    label(key=="pooled")="pooled";
    bad=ismissing(label) | ~ismember(label,["An","B1","pooled"]);
    assert(~any(bad), 'Unrecognized %s labels: %s. Expected An/B1 or 0/1.', ...
        name{1},char(strjoin(unique(label(bad)),', ')));
    pairs.(name{1})=label;
end
end
