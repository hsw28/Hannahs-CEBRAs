function [stats,animalSummary,leaveOneOut,diagonalSummary] = fig4_embedding_stats(pairs,mode,showDiagonals)
% Revised animal-level effects with approximate delete-one-animal intervals.
% No pair-level tests; diagonal controls, if requested, are returned separately.
if nargin<2, mode='all'; end
if nargin<3, showDiagonals=false; end
[stats,animalSummary,leaveOneOut,diagonalSummary]=fig4_animal_analysis(pairs,mode,showDiagonals);
end
