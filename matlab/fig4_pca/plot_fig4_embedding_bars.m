function [stats,animalSummary,figs] = plot_fig4_embedding_bars(pairs,mode,showDiagonals)
% Compatibility entry point for the revised animal-level plots (no bars/stars).
% Third argument now SHOWS diagonal controls separately; never pools them.
% Legacy 'grouped' mode maps to all three comparisons plus their summary.
% Use plot_fig4_embedding_animals directly to also receive leaveOneOut.
if nargin<2, mode='all'; end
if nargin<3, showDiagonals=false; end
mode=validatestring(mode,{'all','grouped','pooled','separate'});
if strcmp(mode,'grouped'), mode='all'; end
[stats,animalSummary,~,figs]=plot_fig4_embedding_animals(pairs,showDiagonals,mode);
end
