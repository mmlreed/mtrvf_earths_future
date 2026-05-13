function fig = plot_uncertainty_boxplots_ero_dep(inputCsv, varargin)
% Faceted grouped boxplots for erosion/deposition rate uncertainty (interactive).
%
% Default behavior (backward compatible):
%   Left panel:  {'OnMine','OffHill'}
%   Right panel: {'OffLarge'}   (from the SAME inputCsv)
%
% New behavior:
%   If 'RightUncertaintyCsv' is provided, the right panel is built from that CSV
%   (replacing the old right panel drawn from inputCsv).
%
% Box: median ± IQR/2   Whiskers: 95% (p2.5..p97.5) or 68% (p16..p84)
% Colors: Erosion red (#d62728), Deposition blue (#1f77b4)
%
% Units:
%   Left CSV assumed mm/kyr; set 'ToMmYr', true to scale left to mm/yr.
%   Right CSV: you control with 'RightScale' + 'RightUnitsLabel' (defaults to m^3/m/yr
%   when RightUncertaintyCsv is used and RightUnitsLabel not set).
%
% Typical (NEW):
% fig = plot_uncertainty_boxplots_faceted_interactive('erosion_deposition_uncertainty.csv', ...
%   'RightUncertaintyCsv','segment_rates_uncertainty.csv', ...
%   'RightEstimatorContains','aggregate_rate', 'RightClassLabel','StreamSide', ...
%   'ToMmYr',true,'YLimLeft',[0 1.2],'YLimRight',[0 3.0], ...
%   'FigureSize',[8 3.2],'FontSize',10,'Output','ed_facets_streamside.png','SaveSVG',true,'Wait',true);

% ---------- args ----------
p = inputParser;
p.addRequired('inputCsv', @(s)ischar(s)||isstring(s));
p.addParameter('Output','',@(s)ischar(s)||isstring(s));     % autosave if non-empty
p.addParameter('SaveSVG',false,@islogical);
p.addParameter('SaveFIG',false,@islogical);
p.addParameter('FIGPath','',@(s)ischar(s)||isstring(s));
p.addParameter('Whiskers',95,@(x)isscalar(x)&&ismember(x,[68 95]));

% Left panel class selection (from inputCsv)
p.addParameter('LeftClasses',{'OnMine','OffHill'},@(c)iscellstr(c)||all(cellfun(@isstring,c)));

% Backward-compatible right panel class selection (from inputCsv, ONLY used if RightUncertaintyCsv is empty)
p.addParameter('RightClasses',{'OffLarge'},@(c)iscellstr(c)||all(cellfun(@isstring,c)));

% NEW: right panel from a second uncertainty CSV (stream-side)
p.addParameter('RightUncertaintyCsv','',@(s)ischar(s)||isstring(s));
p.addParameter('RightClassLabel','StreamSide',@(s)ischar(s)||isstring(s));
p.addParameter('RightEstimatorContains','aggregate_rate',@(s)ischar(s)||isstring(s)); % for stream-side schema
p.addParameter('RightUnitsLabel','',@(s)ischar(s)||isstring(s));
p.addParameter('RightScale',[],@(v)isnumeric(v)&&isscalar(v) || isempty(v)); % if empty -> auto

p.addParameter('ShareY',false,@islogical);
p.addParameter('YLimLeft',[],@(v)isnumeric(v)&&numel(v)==2||isempty(v));
p.addParameter('YLimRight',[],@(v)isnumeric(v)&&numel(v)==2||isempty(v));
p.addParameter('DPI',160,@(x)isnumeric(x)&&isscalar(x));
p.addParameter('Title','Erosion & Deposition Rates — Uncertainty Boxplots',@(s)ischar(s)||isstring(s));

% Left units
p.addParameter('UnitsLabel','',@(s)ischar(s)||isstring(s));
p.addParameter('ToMmYr',false,@islogical);

% Optional point estimates overlay (expects class column)
p.addParameter('PointsCsv','',@(s)ischar(s)||isstring(s));
p.addParameter('PointsECol','rate_erosion_mm_kyr',@(s)ischar(s)||isstring(s));
p.addParameter('PointsDCol','rate_deposition_mm_kyr',@(s)ischar(s)||isstring(s));

p.addParameter('FigureSize',[],@(v)isnumeric(v)&&numel(v)==2||isempty(v));
p.addParameter('FontSize',10,@(x)isnumeric(x)&&isscalar(x));
p.addParameter('Interactive',true,@islogical);
p.addParameter('Wait',false,@islogical);
p.addParameter('AskToSave',true,@islogical);
p.parse(inputCsv,varargin{:});
args = p.Results;

% Colors
E_COLOR = hex2rgb('#d62728');  % red
D_COLOR = hex2rgb('#1f77b4');  % blue

% ---------- Left units ----------
if args.ToMmYr
    SCALE_L = 0.001;  UNITS_L = 'mm/yr';
else
    SCALE_L = 1.0;    UNITS_L = 'mm/kyr';
end
if strlength(args.UnitsLabel)>0
    UNITS_L = char(args.UnitsLabel);
end

% ---------- load LEFT CSV ----------
if ~isfile(args.inputCsv), error('CSV not found: %s', char(args.inputCsv)); end
T = readtable(args.inputCsv, 'TextType','string');

% normalize class col
ci = find(strcmpi(T.Properties.VariableNames,'class'),1);
if isempty(ci), error('CSV must contain a ''class'' column: %s', char(args.inputCsv)); end
T.Properties.VariableNames{ci} = 'class';

% drop ALL
T = T(~strcmpi(T.class,'ALL'),:);

classesInCsv = unique(T.class,'stable');
rowByClassL = containers.Map;
for i = 1:numel(classesInCsv)
    cls = classesInCsv{i};
    rowByClassL(cls) = T(find(strcmp(T.class,cls),1,'first'),:);
end

leftClasses = args.LeftClasses( ismember(args.LeftClasses, classesInCsv) );

% ---------- RIGHT panel source ----------
useRightCsv = strlength(string(args.RightUncertaintyCsv))>0;

if ~useRightCsv
    % Backward-compatible: right panel classes from LEFT table
    rightClasses = args.RightClasses(ismember(args.RightClasses, classesInCsv));
    rowByClassR = rowByClassL;
    SCALE_R = SCALE_L;
    UNITS_R = UNITS_L;
else
    rcsv = string(args.RightUncertaintyCsv);
    if ~isfile(rcsv), error('RightUncertaintyCsv not found: %s', char(rcsv)); end
    TR = readtable(rcsv, 'TextType','string');

    % If TR already has class + rateE_... schema, use it directly.
    rci = find(strcmpi(TR.Properties.VariableNames,'class'),1);
    hasClassSchema = ~isempty(rci);

    if hasClassSchema
        TR.Properties.VariableNames{rci} = 'class';
        TR = TR(~strcmpi(TR.class,'ALL'),:);
        rClassesInCsv = unique(TR.class,'stable');

        rowByClassR = containers.Map;
        for i = 1:numel(rClassesInCsv)
            cls = rClassesInCsv{i};
            rowByClassR(cls) = TR(find(strcmp(TR.class,cls),1,'first'),:);
        end

        % Use RightClasses if user provided; else take all classes in TR
        rightClasses = args.RightClasses(ismember(args.RightClasses, rClassesInCsv));
        if isempty(rightClasses)
            rightClasses = cellstr(rClassesInCsv);
        end

    else
        % Stream-side schema: estimator + erosion_* + deposition_* columns.
        % Convert to a 1-row class-style table compatible with the existing plotting code.
        clsLabel = string(args.RightClassLabel);
        estNeedle = string(args.RightEstimatorContains);

        TR1 = convertStreamUncertaintyToClassRow(TR, clsLabel, estNeedle);
        rowByClassR = containers.Map;
        rowByClassR(char(clsLabel)) = TR1(1,:);
        rightClasses = {char(clsLabel)};
    end

    % Right units/scaling defaults:
    % - If user doesn't specify RightScale, default to 1 (no scaling).
    % - If user doesn't specify RightUnitsLabel, default to m^3/m/yr.
    if isempty(args.RightScale)
        SCALE_R = 1.0;
    else
        SCALE_R = double(args.RightScale);
    end

    if strlength(string(args.RightUnitsLabel))>0
        UNITS_R = char(args.RightUnitsLabel);
    else
        UNITS_R = 'm^3/m/yr';
    end
end

if isempty(leftClasses) && isempty(rightClasses)
    error('No classes found for either panel. Check LeftClasses/RightClasses and CSV contents.');
end

% ---------- stats ----------
statsLeft  = buildPanelStats(rowByClassL, leftClasses,  args.Whiskers, SCALE_L);
statsRight = buildPanelStats(rowByClassR, rightClasses, args.Whiskers, SCALE_R);

[posL, xticksL] = positionsForClasses(numel(leftClasses), 1.0, 0.3, 1.0);
[posR, xticksR] = positionsForClasses(numel(rightClasses),1.0, 0.3, 1.0);

% ---------- figure ----------
if isempty(args.FigureSize)
    totalBoxes = numel(statsLeft)+numel(statsRight);
    widthIn = max(8.0, 0.7*totalBoxes + 4.0); heightIn = 5.0;
else
    widthIn = args.FigureSize(1); heightIn = args.FigureSize(2);
end
fig = figure('Units','inches','Position',[0.5 0.5 widthIn heightIn], ...
             'Color','w','Name','E/D Uncertainty (Faceted)','NumberTitle','off');
tlo = tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');

axL = nexttile(tlo,1);
drawBxp(axL, statsLeft, posL, E_COLOR, D_COLOR);
axL.YGrid='on'; axL.GridLineStyle='--'; axL.GridAlpha=0.5;
axL.XTick = xticksL; axL.XTickLabel = leftClasses; axL.FontSize = args.FontSize;
ylabel(axL, sprintf('Rate (%s)',UNITS_L));
title(axL, args.Title,'FontWeight','normal');

axR = nexttile(tlo,2);
drawBxp(axR, statsRight, posR, E_COLOR, D_COLOR);
axR.YGrid='on'; axR.GridLineStyle='--'; axR.GridAlpha=0.5;
axR.XTick = xticksR; axR.XTickLabel = rightClasses; axR.FontSize = args.FontSize;

% If units differ, label right axis too (avoids ambiguity)
if ~strcmpi(UNITS_L, UNITS_R)
    ylabel(axR, sprintf('Rate (%s)',UNITS_R));
end

if args.ShareY && ~isempty(leftClasses) && ~isempty(rightClasses)
    linkaxes([axL,axR],'y');
end
if ~isempty(args.YLimLeft),  ylim(axL,args.YLimLeft);  end
if ~isempty(args.YLimRight), ylim(axR,args.YLimRight); end

% Optional point estimates overlay (still only works if points CSV has matching class labels)
if ~isempty(args.PointsCsv) && isfile(args.PointsCsv)
    P = readtable(args.PointsCsv,'TextType','string');
    pci = find(strcmpi(P.Properties.VariableNames,'class'),1);
    if ~isempty(pci)
        P.Properties.VariableNames{pci}='class';
        pts = containers.Map;
        for i=1:height(P)
            cls = char(P.class(i));
            eVal = getFieldSafe(P,i, args.PointsECol);
            dVal = getFieldSafe(P,i, args.PointsDCol);
            if ~isnan(eVal)||~isnan(dVal), pts(cls)=[eVal*SCALE_L, dVal*SCALE_L]; end
        end

        % left
        if ~isempty(leftClasses)
            [xE,yE,xD,yD]=deal([]);
            for i=1:numel(leftClasses)
                cls=leftClasses{i};
                if isKey(pts,cls)
                    v=pts(cls);
                    if isfinite(v(1)), xE(end+1)=posL(2*i-1); yE(end+1)=v(1); end %#ok<AGROW>
                    if isfinite(v(2)), xD(end+1)=posL(2*i  ); yD(end+1)=v(2); end %#ok<AGROW>
                end
            end
            hold(axL,'on');
            if ~isempty(xE), plot(axL,xE,yE,'d','MarkerSize',5,'MarkerFaceColor',E_COLOR,'MarkerEdgeColor',E_COLOR); end
            if ~isempty(xD), plot(axL,xD,yD,'o','MarkerSize',4,'MarkerFaceColor',D_COLOR,'MarkerEdgeColor',D_COLOR); end
        end

        % right (only if points CSV has a matching label)
        if ~isempty(rightClasses)
            [xE,yE,xD,yD]=deal([]);
            for i=1:numel(rightClasses)
                cls=rightClasses{i};
                if isKey(pts,cls)
                    v=pts(cls);
                    if isfinite(v(1)), xE(end+1)=posR(2*i-1); yE(end+1)=v(1); end %#ok<AGROW>
                    if isfinite(v(2)), xD(end+1)=posR(2*i  ); yD(end+1)=v(2); end %#ok<AGROW>
                end
            end
            hold(axR,'on');
            if ~isempty(xE), plot(axR,xE,yE,'d','MarkerSize',5,'MarkerFaceColor',E_COLOR,'MarkerEdgeColor',E_COLOR); end
            if ~isempty(xD), plot(axR,xD,yD,'o','MarkerSize',4,'MarkerFaceColor',D_COLOR,'MarkerEdgeColor',D_COLOR); end
        end
    end
end

% Legend (use dummy patches so legend shows colored boxes)
legE = patch(axL,[NaN NaN NaN NaN],[NaN NaN NaN NaN],E_COLOR,'FaceAlpha',0.6,'EdgeColor','k','Visible','off');
legD = patch(axL,[NaN NaN NaN NaN],[NaN NaN NaN NaN],D_COLOR,'FaceAlpha',0.6,'EdgeColor','k','Visible','off');
hasPE = ~isempty(findobj(axL,'Type','line','-and','Marker','d')) || ~isempty(findobj(axL,'Type','line','-and','Marker','o'));
if hasPE
    legPE = line(axL,NaN,NaN,'LineStyle','none','Marker','d','Color',E_COLOR,'MarkerFaceColor',E_COLOR,'Visible','off');
    legPD = line(axL,NaN,NaN,'LineStyle','none','Marker','o','Color',D_COLOR,'MarkerFaceColor',D_COLOR,'Visible','off');
    lh = [legE,legD,legPE,legPD]; lt = {'Erosion (E)','Deposition (D)','Point est. (E)','Point est. (D)'};
else
    lh = [legE,legD]; lt = {'Erosion (E)','Deposition (D)'};
end
lgd = legend(axL, lh, lt, 'Box','off','Location','best');
lgd.FontSize = axL.FontSize*0.9;

% File→Save menu
mFile = uimenu(fig,'Text','File');
uimenu(mFile,'Text','Save PNG',         'MenuSelectedFcn',@(~,~) doSave('png',fig,args));
uimenu(mFile,'Text','Save SVG (vector)','MenuSelectedFcn',@(~,~) doSave('svg',fig,args));
uimenu(mFile,'Text','Save FIG (MATLAB)','MenuSelectedFcn',@(~,~) doSave('fig',fig,args));
if args.AskToSave, fig.CloseRequestFcn = @(src,~) onClose(src,args); end

% --- AUTOSAVE whenever Output is given (interactive or not) ---
if strlength(string(args.Output))>0
    doSave('png',fig,args);
    if args.SaveSVG, doSave('svg',fig,args); end
    if args.SaveFIG, doSave('fig',fig,args); end
end

if args.Wait, uiwait(fig); end
if nargout<1, clear fig; end
end

% ================= helpers =================

function TR1 = convertStreamUncertaintyToClassRow(TR, classLabel, estimatorContains)
% Converts a "stream-side" uncertainty CSV schema into the class+rateE_/rateD_ schema.
%
% Expected stream schema columns (case-insensitive; '.' may be read as '_'):
%   estimator
%   erosion_median, erosion_p2.5, erosion_p16, erosion_p84, erosion_p97.5, erosion_IQR
%   deposition_median, deposition_p2.5, deposition_p16, deposition_p84, deposition_p97.5, deposition_IQR
%
% If multiple rows exist, selects the first row whose estimator contains estimatorContains;
% otherwise uses row 1.

% Find row
ri = 1;
ei = lookupVar(TR,'estimator');
if ~isempty(ei) && strlength(estimatorContains)>0
    est = string(TR{:,ei});
    hit = find(contains(lower(est), lower(estimatorContains)), 1, 'first');
    if ~isempty(hit), ri = hit; end
end

% Pull fields robustly
e_med  = getFieldSafe(TR,ri,"erosion_median");
e_p2   = getFieldSafe(TR,ri,"erosion_p2.5");
e_p16  = getFieldSafe(TR,ri,"erosion_p16");
e_p84  = getFieldSafe(TR,ri,"erosion_p84");
e_p97  = getFieldSafe(TR,ri,"erosion_p97.5");
e_iqr  = getFieldSafe(TR,ri,"erosion_IQR");

d_med  = getFieldSafe(TR,ri,"deposition_median");
d_p2   = getFieldSafe(TR,ri,"deposition_p2.5");
d_p16  = getFieldSafe(TR,ri,"deposition_p16");
d_p84  = getFieldSafe(TR,ri,"deposition_p84");
d_p97  = getFieldSafe(TR,ri,"deposition_p97.5");
d_iqr  = getFieldSafe(TR,ri,"deposition_IQR");

% Build a 1-row class-style table (use valid MATLAB varnames: p2_5, p97_5)
TR1 = table(string(classLabel), ...
    e_med, e_p2, e_p16, e_p84, e_p97, e_iqr, ...
    d_med, d_p2, d_p16, d_p84, d_p97, d_iqr, ...
    'VariableNames', {'class', ...
    'rateE_median','rateE_p2_5','rateE_p16','rateE_p84','rateE_p97_5','rateE_IQR', ...
    'rateD_median','rateD_p2_5','rateD_p16','rateD_p84','rateD_p97_5','rateD_IQR'});
end

function stats = buildPanelStats(rowByClass, classList, whiskers, scale)
N = numel(classList);
stats = repmat(struct('med',NaN,'q1',NaN,'q3',NaN,'whislo',NaN,'whishi',NaN,'isE',true),1,2*N);
k=1;
for i=1:N
    cls = classList{i};
    row = rowByClass(cls);
    stats(k)   = buildOne(row,true, whiskers,scale); stats(k).isE=true;  k=k+1;
    stats(k)   = buildOne(row,false,whiskers,scale); stats(k).isE=false; k=k+1;
end
end

function s = buildOne(row, isE, whiskers, scale)
pref = ternary(isE,'rateE_','rateD_');

med = getFieldSafe(row,1,pref+"median");
iqr = getFieldSafe(row,1,pref+"IQR");
if ~isfinite(iqr) || iqr<=0
    p16 = getFieldSafe(row,1,pref+"p16");
    p84 = getFieldSafe(row,1,pref+"p84");
    if isfinite(p16)&&isfinite(p84), iqr = 0.675*(p84-p16); end
end

med = med*scale; iqr = iqr*scale;

if isfinite(med)&&isfinite(iqr)&&iqr>=0
    q1 = med-0.5*iqr; q3 = med+0.5*iqr; if q1>q3, [q1,q3]=deal(q3,q1); end
else
    q1=NaN; q3=NaN;
end

if whiskers==95
    whislo = getFieldSafe(row,1,pref+"p2.5");
    whishi = getFieldSafe(row,1,pref+"p97.5");
else
    whislo = getFieldSafe(row,1,pref+"p16");
    whishi = getFieldSafe(row,1,pref+"p84");
end

if isfinite(whislo), whislo=whislo*scale; else, whislo=q1; end
if isfinite(whishi), whishi=whishi*scale; else, whishi=q3; end
if isfinite(q1)&&isfinite(whislo), whislo=min(whislo,q1); end
if isfinite(q3)&&isfinite(whishi), whishi=max(whishi,q3); end

s = struct('med',med,'q1',q1,'q3',q3,'whislo',whislo,'whishi',whishi,'isE',isE);
end

function [pos, xticks] = positionsForClasses(nClasses,gap,offset,startX)
pos=zeros(1,2*nClasses); xticks=zeros(1,nClasses); x=startX;
for i=1:nClasses
    pos(2*i-1)=x-offset; pos(2*i)=x+offset; xticks(i)=x;
    x=x+gap+1.0;
end
end

function drawBxp(ax, stats, positions, eColor, dColor)
if isempty(stats), return; end
axes(ax); hold(ax,'on'); ax.Layer='top';
n=numel(stats); boxHalf=0.15; capHalf=0.10;
for i=1:n
    s=stats(i); x=positions(i); col=eColor; if ~s.isE, col=dColor; end
    if isfinite(s.q1)&&isfinite(s.q3)
        patch(ax,[x-boxHalf x+boxHalf x+boxHalf x-boxHalf],[s.q1 s.q1 s.q3 s.q3], ...
              col,'FaceAlpha',0.6,'EdgeColor','k','LineWidth',1.0);
    end
    if isfinite(s.med)
        plot(ax,[x-boxHalf x+boxHalf],[s.med s.med],'-','Color',col,'LineWidth',2.0);
    end
    whiskCol=[0.25 0.25 0.25]; lw=1.25;
    if isfinite(s.whislo)&&isfinite(s.q1)
        if s.whislo < s.q1, plot(ax,[x x],[s.whislo s.q1],'-','Color',whiskCol,'LineWidth',lw); end
        plot(ax,[x-capHalf x+capHalf],[s.whislo s.whislo],'-','Color',whiskCol,'LineWidth',lw);
    end
    if isfinite(s.whishi)&&isfinite(s.q3)
        if s.whishi > s.q3, plot(ax,[x x],[s.q3 s.whishi],'-','Color',whiskCol,'LineWidth',lw); end
        plot(ax,[x-capHalf x+capHalf],[s.whishi s.whishi],'-','Color',whiskCol,'LineWidth',lw);
    end
end
xlim(ax,[min(positions)-0.6, max(positions)+0.6]); box(ax,'on');
end

function idx = lookupVar(T, name)
vars = T.Properties.VariableNames;
name = char(name);
idx = find(strcmp(vars,name),1);
if isempty(idx), idx = find(strcmpi(vars,name),1); end
if isempty(idx)
    n2 = strrep(name,'.','_');
    idx = find(strcmp(vars,n2),1);
    if isempty(idx), idx = find(strcmpi(vars,n2),1); end
end
end

function val = getFieldSafe(Trow, irow, name)
idx = lookupVar(Trow, name);
if isempty(idx), val = NaN; return; end
v = Trow{irow, idx};
if iscell(v), v = v{1}; end
val = double(v);
if ~isfinite(val), val = NaN; end
end

function onClose(f,args)
try
    S = uiconfirm(f,"Save before closing?","Save", ...
        'Options',{'PNG','PNG+SVG','PNG+SVG+FIG','No'}, ...
        'DefaultOption',1,'CancelOption',4);
catch
    S='No';
end
switch S
    case 'PNG',         doSave('png',f,args);
    case 'PNG+SVG',     doSave('png',f,args); doSave('svg',f,args);
    case 'PNG+SVG+FIG', doSave('png',f,args); doSave('svg',f,args); doSave('fig',f,args);
end
delete(f);
end

function doSave(kind, fig, args)
base = string(args.Output);
if strlength(base)==0
    [file,path] = uiputfile({'*.png';'*.svg';'*.fig'},'Save figure as');
    if isequal(file,0), return; end
    base = fullfile(path,file);
end
[folder,name,~] = fileparts(base);
switch lower(kind)
    case 'png'
        out = fullfile(folder, name + ".png");
        if exist('exportgraphics','file')
            exportgraphics(fig, out, 'Resolution', args.DPI);
        else
            print(fig, out, '-dpng', sprintf('-r%d',args.DPI));
        end
        fprintf("Wrote: %s\n", out);
    case 'svg'
        out = fullfile(folder, name + ".svg");
        if exist('exportgraphics','file')
            exportgraphics(fig,out,'ContentType','vector');
        else
            print(fig, out, '-dsvg');
        end
        fprintf("Wrote: %s\n", out);
    case 'fig'
        out = string(args.FIGPath);
        if strlength(out)==0, out = fullfile(folder,name + ".fig"); end
        savefig(fig, out); fprintf("Wrote: %s\n", out);
end
end

function out = ternary(cond,a,b); if cond, out=a; else, out=b; end; end
function rgb = hex2rgb(hex); hex=char(hex); hex=strrep(hex,'#',''); rgb=[hex2dec(hex(1:2)) hex2dec(hex(3:4)) hex2dec(hex(5:6))]/255; end