function [results,pairs,stats] = run_fig4_pca_matlab(inputDir,nSplits,ldaShrinkage)
% Run matched PCA, regularized LDA, and CEBRA analyses of Fig. 4 inputs.
% Display the comparison figure and return tables; no files are written.
% Run prepare_fig4_inputs.py once to transfer NPZ arrays to MATLAB files.
if nargin<1
    inputDir=fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), ...
        'outputs','fig4_pca_matlab');
end
if nargin<2, nSplits=20; end
if nargin<3, ldaShrinkage=0.1; end
validateattributes(nSplits,{'numeric'},{'scalar','integer','positive'});
validateattributes(ldaShrinkage,{'numeric'},{'scalar','real','finite','>',0,'<=',1});
rng(20261202,'twister');
rats=["rat0222","rat0307","rat0313","rat0314","rat0816"];
envs=["An","B1"];
for e=1:2
    for i=1:5
        k=(e-1)*5+i;
        a=load(fullfile(inputDir,rats(i)+"_"+envs(e)+"_input.mat"));
        [z,reference]=averageRuns(a.embeddingRuns);
        recordings(k)=struct('rat',rats(i),'session',envs(e),'date',a.date, ...
            'X',a.X,'Z',z,'y',double(a.y),'trialId',double(a.trialId), ...
            'embeddingFitIdx',(1:size(a.X,1))','referenceRun',reference, ...
            'frameIdx',a.frameIdx,'timestamps',a.timestamps,'csTrialId',a.csTrialId, ...
            'neuralSource',a.neuralSource,'labelSource',a.labelSource, ...
            'embeddingSource',a.embeddingSource); %#ok<AGROW>
    end
end
jobs=struct([]); comparisons=[1,1;1,2;2,2];
for split=1:nSplits
    % Shared calibration/test partition across methods and all rat pairs.
    for k=1:10
        ids=unique(recordings(k).trialId); ids=ids(randperm(numel(ids)));
        n=floor(numel(ids)/2);
        align{k}=find(ismember(recordings(k).trialId,ids(1:n))); %#ok<AGROW>
        decode{k}=find(ismember(recordings(k).trialId,ids(n+1:end))); %#ok<AGROW>
        % Diagonal requires independent decoder training and evaluation.
        remaining=ids(n+1:end); cut=floor(numel(remaining)/2);
        withinTrain{k}=find(ismember(recordings(k).trialId,remaining(1:cut))); %#ok<AGROW>
        withinTest{k}=find(ismember(recordings(k).trialId,remaining(cut+1:end))); %#ok<AGROW>
    end
    for c=1:3
        for s=1:5
            for t=1:5
                si=(comparisons(c,1)-1)*5+s; ti=(comparisons(c,2)-1)*5+t;
                sd=decode{si}; te=decode{ti};
                if si==ti, sd=withinTrain{si}; te=withinTest{ti}; end
                q=struct('source',si,'target',ti,'sourceAlign',align{si}, ...
                    'sourceDecode',sd,'targetAlign',align{ti},'targetTest',te, ...
                    'run',1,'split',split);
                if isempty(jobs), jobs=q; else, jobs(end+1)=q; end %#ok<AGROW>
            end
        end
    end
end
[results,pairs]=fig4_pca_compare(recordings,jobs,[],0.1,ldaShrinkage);
[stats,~]=plot_fig4_embedding_bars(pairs);
end

function [z,reference] = averageRuns(runs)
% Same reference-selection/orthogonal average as the original Python code.
n=size(runs,1); distance=zeros(n);
for t=1:n
    target=squeeze(runs(t,:,:));
    for s=1:n
        aligned=alignPoints(squeeze(runs(s,:,:)),target);
        distance(t,s)=sqrt(mean((aligned-target).^2,'all'));
    end
end
[~,reference]=min(mean(distance,2));
target=squeeze(runs(reference,:,:)); z=zeros(size(target));
for s=1:n, z=z+alignPoints(squeeze(runs(s,:,:)),target)/n; end
end

function z = alignPoints(x,y)
mx=mean(x,1); my=mean(y,1); [u,~,v]=svd((x-mx)'*(y-my));
z=(x-mx)*(u*v')+my;
end

function plotComparison(p)
figure('Color','w','Position',[100,100,1050,370],'Visible','on', ...
    'Name','Fig. 4: PCA, LDA and CEBRA','NumberTitle','off');
tiledlayout(1,3,'Padding','compact');
combos=["An","An";"An","B1";"B1","B1"];
summary=cell(3,8);
for c=1:3
    use=p.SourceRat~=p.TargetRat & p.SourceSession==combos(c,1) & p.TargetSession==combos(c,2);
    a=p.mean_mean_PCAAccuracy(use); b=p.mean_mean_CEBRAAccuracy(use);
    l=p.mean_mean_LDAAccuracy(use);
    assert(numel(a)==20);
    nexttile; plot(1:3,[a,l,b]','-o','Color',[.7,.7,.7],'MarkerSize',3); hold on;
    plot(1:3,[mean(a),mean(l),mean(b)],'-ko','LineWidth',2,'MarkerFaceColor','k');
    yline(.2,':','Chance'); xlim([.7,3.3]); ylim([0,1]);
    xticks(1:3); xticklabels({'PCA','LDA','CEBRA'}); ylabel('Accuracy');
    title(sprintf('%s to %s',combos(c,1),combos(c,2)));
    summary(c,:)={combos(c,1),combos(c,2),mean(a),mean(l),mean(b), ...
        100*mean(b-a),100*mean(b-l),100*mean(l-a)};
end
sgtitle('Task-informed alignment; each gray line is one ordered rat pair');
summary=cell2table(summary,'VariableNames', ...
    {'SourceSession','TargetSession','PCAAccuracy','LDAAccuracy','CEBRAAccuracy', ...
    'CEBRAMinusPCA_pp','CEBRAMinusLDA_pp','LDAMinusPCA_pp'});
disp(summary);
end
