function fig = plot_rat_learning_aligned()
%PLOT_RAT_LEARNING_ALIGNED Plot original percentages from the pasted table.
% Last observed entry in each pre-break column is assumed to be A(n).
% Only B(1) and B(2) are shown after the one-day break.

names = {'0816','0222','0307','0313','0314'};
N = NaN;
pre = [ ...
 34 66 33 24 20;
 12 48 18 30 42;
 26 50 42 14 32;
 28 50 46 26 36;
 38 44 48 24 40;
 36 42 44 32 70;
 46 36 44 16 48;
 44 70 36 16 34;
 22 60 36 30 50;
 32 58 60 26 82;
 86 66 46 52 52;
 84 72 34 48 72;
 48 86 52 64 76;
 40 80 52 62 86;
 72  N 50 47  N;
 68  N 70 52  N;
 70  N 58 74  N;
  N  N 58 84  N;
  N  N 46 64  N;
  N  N 74 74  N;
  N  N 56  N  N;
  N  N 78  N  N;
  N  N 70  N  N;
  N  N 70  N  N];
post = [88 86 50 72 76;
        92 80 73 78 82];

fig = figure('Color','w','Position',[100 100 1000 450]);
ax = axes(fig); hold(ax,'on');
% MATLAB palette, ordered by the rat IDs in names above.
colors = [0.4660 0.6740 0.1880;  % 0816 green
          0.0000 0.4470 0.7410;  % 0222 blue
          0.8500 0.3250 0.0980;  % 0307 orange
          0.9290 0.6940 0.1250;  % 0313 yellow
          0.4940 0.1840 0.5560]; % 0314 purple
for r = 1:5
    last = find(isfinite(pre(:,r)),1,'last');
    first = find(isfinite(pre(:,r)),1,'first');
    x = (first:last)-last;
    plot(ax,x,pre(first:last,r),'-o','Color',colors(r,:), ...
        'LineWidth',1.6,'MarkerSize',4,'DisplayName',names{r});
    % Separate segments keep the A/B break visible.
    plot(ax,2:3,post(:,r),'-o','Color',colors(r,:), ...
        'LineWidth',1.6,'MarkerSize',4,'HandleVisibility','off');
end
xline(ax,0,':','A(n)','HandleVisibility','off');
xline(ax,2,':','B(1)','HandleVisibility','off');
xline(ax,3,':','B(2)','HandleVisibility','off');
xlabel(ax,'Session relative to A(n)');
ylabel(ax,'CR rate (%)'); ylim(ax,[0 100]);
legend(ax,'Location','southwest','Box','off');
box(ax,'off');
end
