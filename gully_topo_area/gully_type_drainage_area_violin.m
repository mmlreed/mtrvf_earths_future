%% gully_type_violin_winsor_log_medianFG_MATLAB2023a.m
% Grouped violin + points from CSV (MATLAB 2023a), grouped by Gully_Type
% - Canonicalizes Gully_Type (trim + UPPERCASE) so "bo" == "BO"
% - Winsorizes (settable low/high percentiles), default [0.5 99.5]
% - Defaults to log(y) transform for plotting (ln or log10)
% - Smooth violins (dense evaluation grid) + raw points jittered inside violin
% - Foregrounds the median indicator by drawing it LAST (on top), thicker, with optional marker
%
% Notes:
% - Uses ksdensity (Statistics and Machine Learning Toolbox).
% - Avoids finite numeric Support=[L U] in ksdensity to prevent the common support error.

clear; close all; clc;

%% ===================== USER SETTINGS =====================
csvPath  = "Y:\kentucky_gully_stats\all_datasets\Drainage_area_fd8\all_datasets_drainage_area_fd8_m.csv";  
% gullyVar = "Gully_Type";
gullyVar = "Gully_Type";
valueVar = "max20_2";                   % <-- numeric column to plot; 

% Winsorization percentiles [low high]. Set [] to disable.
winsorPct = [0.1 99.9];          % 
winsorizeByGroup = true;         % true = per gully type, false = global

% Plot on log(y) by default
useLog = true;                   % default ON
logMode = "log10";                 % "log" (natural) or "log10"
nonpositivePolicy = "clip";      % "clip" (recommended) or "drop"

% If metric cannot be negative BEFORE log (counts, drainage area), keep true.
forceNonnegativePreLog = true;

% Stable group order (recommended). Must match canonical form (UPPERCASE default here).
% desiredOrder = strings(0,1);
% Example:
desiredOrder = ["BO","FILL","TOE","DRAINAGE","SIDE","ROAD"]';

% Editable colormap (must match number of groups after canonicalization/ordering)

% gully types
hexColors = [
    "#1f77b4"
    "#ff7f0e"
    "#2ca02c"
    "#d62728"
    "#9467bd"
    "#17becf"
];

% % regions
% hexColors =["#66C2A5" "#A6D854" "#1FF1F3" "#FC8D62" "#E78AC3" "#8DA0CB" "#FFD92F"];

% Aesthetics
maxHalfWidth = 0.40;
kdeN         = 900;    % smooth outline
violinAlpha  = 0.22;
ptSize       = 14;
ptAlpha      = 0.55;
edgeAlpha    = 0.12;
maxPointsPerGroup = inf; % e.g., 4000 for huge groups

% Foreground median styling (drawn last)
medianLineWidth  = 2.5;
medianColor      = "k";   % "k" or [0 0 0]
medianMarker     = "o";   % "" to disable marker
medianMarkerSize = 5;

%% ===================== READ + VALIDATE =====================
T = readtable(csvPath, "PreserveVariableNames", true);

% Resolve column names case-insensitively
gullyVar = resolveVarName(T, gullyVar);

if strlength(valueVar) == 0
    isNum = varfun(@isnumeric, T, "OutputFormat","uniform");
    numVars = string(T.Properties.VariableNames(isNum));
    numVars = setdiff(numVars, gullyVar, "stable");
    if numel(numVars) ~= 1
        error("Set valueVar explicitly. Numeric columns found: %s", strjoin(numVars, ", "));
    end
    valueVar = numVars(1);
else
    valueVar = resolveVarName(T, valueVar);
end

yRaw = T.(valueVar);
gRaw = T.(gullyVar);

%% ===================== CANONICALIZE GROUP LABELS =====================
gStr = string(gRaw);
gStr = strtrim(gStr);
gStr = upper(gStr); % canonical: "BO" and "bo" collapse

bad = (gStr == "") | ismissing(gStr) | matches(gStr, ["NA","N/A","NULL","NONE"], "IgnoreCase", true);
gStr(bad) = missing;

%% ===================== CLEAN NUMERIC + FILTER =====================
mask = isfinite(yRaw) & ~ismissing(gStr);
y = yRaw(mask);
gStr = gStr(mask);

if isempty(y)
    error("No finite numeric values after filtering.");
end

% If metric should be nonnegative, clamp tiny negatives and drop true negatives
if forceNonnegativePreLog
    tol = max(1e-12, 1e-10 * max(1, max(abs(y))));
    smallNeg = (y < 0) & (y > -tol);
    y(smallNeg) = 0;

    trueNeg = (y < 0);
    if any(trueNeg)
        warning("Dropping %d negative values (min=%g) with forceNonnegativePreLog=true.", nnz(trueNeg), min(y(trueNeg)));
        y(trueNeg) = [];
        gStr(trueNeg) = [];
    end
end

%% ===================== WINSORIZATION =====================
if ~isempty(winsorPct)
    if numel(winsorPct) ~= 2 || winsorPct(1) < 0 || winsorPct(2) > 100 || winsorPct(1) >= winsorPct(2)
        error("winsorPct must be [low high] with 0 <= low < high <= 100, or [] to disable.");
    end

    if winsorizeByGroup
        [uGroups, ~, gi] = unique(gStr);
        yW = y;
        for k = 1:numel(uGroups)
            idx = (gi == k);
            yW(idx) = winsorizeVec(y(idx), winsorPct(1), winsorPct(2));
        end
        y = yW;
    else
        y = winsorizeVec(y, winsorPct(1), winsorPct(2));
    end

    % Re-apply nonnegative enforcement after winsorization (numeric safety)
    if forceNonnegativePreLog
        y(y < 0 & y > -1e-12) = 0;
        keep = y >= 0;
        y = y(keep);
        gStr = gStr(keep);
    end
end

%% ===================== LOG TRANSFORM (DEFAULT ON) =====================
if useLog
    yPos = y(isfinite(y) & y > 0);
    if isempty(yPos)
        error("useLog=true but no positive values exist in '%s'.", valueVar);
    end

    posFloor = max(min(yPos) * 0.5, realmin("double"));

    switch lower(nonpositivePolicy)
        case "clip"
            y(y <= 0) = posFloor;
        case "drop"
            keep = y > 0;
            y = y(keep);
            gStr = gStr(keep);
        otherwise
            error("nonpositivePolicy must be 'clip' or 'drop'.");
    end

    if logMode == "log10"
        yPlot = log10(y);
        yLab  = "log10(" + valueVar + ")";
    else
        yPlot = log(y);
        yLab  = "ln(" + valueVar + ")";
    end
else
    yPlot = y;
    yLab  = valueVar;
end

%% ===================== CATEGORICAL GROUPS + COLORS =====================
if ~isempty(desiredOrder)
    desiredOrder = desiredOrder(:);
    g = categorical(gStr, desiredOrder, "Ordinal", true);
else
    g = categorical(gStr);
end

cats = categories(g);
nG   = numel(cats);

cmap = hex2rgb(hexColors);
if size(cmap,1) ~= nG
    error("hexColors has %d rows but there are %d groups. Groups detected: %s", ...
        size(cmap,1), nG, strjoin(string(cats), ", "));
end

%% ===================== PLOT =====================
if exist("ksdensity","file") ~= 2
    error("ksdensity not found. Install Statistics and Machine Learning Toolbox.");
end

figure("Color","w");
ax = axes(); hold(ax,"on");

% Store medians and draw them last (foreground)
medians = nan(nG,1);

for i = 1:nG
    yi = yPlot(g == cats{i});
    yi = yi(:);
    yi = yi(isfinite(yi));
    if isempty(yi), continue; end

    % Save median for foreground drawing
    medians(i) = median(yi, "omitnan");

    % Points downsampling (visual-only)
    if isfinite(maxPointsPerGroup) && numel(yi) > maxPointsPerGroup
        idx = randperm(numel(yi), maxPointsPerGroup);
        yiPts = yi(idx);
    else
        yiPts = yi;
    end

    x0 = i;

    % Degenerate group: no KDE
    if numel(yi) < 2 || numel(unique(yi)) == 1
        med = medians(i);
        w0 = maxHalfWidth * 0.12;
        patch(ax, [x0-w0 x0+w0 x0+w0 x0-w0], [med-1e-6 med-1e-6 med+1e-6 med+1e-6], cmap(i,:), ...
            "EdgeColor","none", "FaceAlpha",violinAlpha);

        scatter(ax, x0*ones(size(yiPts)), yiPts, ptSize, "filled", ...
            "MarkerFaceColor", cmap(i,:), "MarkerFaceAlpha", ptAlpha, ...
            "MarkerEdgeColor", "k", "MarkerEdgeAlpha", edgeAlpha);
        continue;
    end

    % Smooth KDE evaluation grid
    loData = min(yi);
    hiData = max(yi);
    if loData == hiData
        loData = loData - 1e-6;
        hiData = hiData + 1e-6;
    end
    pad = max(50*eps(hiData), 1e-6 * max(1, hiData - loData));
    xi = linspace(loData, hiData + pad, kdeN);

    % Robust KDE call:
    % - Avoid finite numeric Support=[L U] to prevent mvksdensity support errors.
    % - If linear space + nonnegative underlying variable, use Support="positive" for better boundary behavior.
    if (~useLog) && forceNonnegativePreLog
        f = ksdensity(yi, xi, "Support", "positive", "BoundaryCorrection", "reflection");
    else
        f = ksdensity(yi, xi);
    end

    if all(f == 0) || any(~isfinite(f))
        continue;
    end

    % Scale to width
    f = f ./ max(f);
    w = f * maxHalfWidth;

    % Violin patch
    X = [x0 - w, fliplr(x0 + w)];
    Y = [xi,     fliplr(xi)];
    patch(ax, X, Y, cmap(i,:), "EdgeColor","none", "FaceAlpha",violinAlpha);

    % Points jittered inside violin width
    wAtY = interp1(xi, w, yiPts, "linear", 0);
    jitter = (rand(size(yiPts)) - 0.5) .* 2 .* wAtY;
    scatter(ax, x0 + jitter, yiPts, ptSize, "filled", ...
        "MarkerFaceColor", cmap(i,:), "MarkerFaceAlpha", ptAlpha, ...
        "MarkerEdgeColor", "k", "MarkerEdgeAlpha", edgeAlpha);
end

% Foreground median indicators (draw last, on top)
for i = 1:nG
    if ~isfinite(medians(i)), continue; end

    plot(ax, [i-maxHalfWidth i+maxHalfWidth], [medians(i) medians(i)], ...
        "-", "Color", medianColor, "LineWidth", medianLineWidth);

    if strlength(string(medianMarker)) > 0
        plot(ax, i, medians(i), medianMarker, ...
            "MarkerSize", medianMarkerSize, ...
            "MarkerFaceColor", medianColor, ...
            "MarkerEdgeColor", medianColor);
    end
end

% Formatting
ax.XLim = [0.5, nG + 0.5];
ax.XTick = 1:nG;
ax.XTickLabel = cats;
ax.TickLabelInterpreter = "none";
xtickangle(ax, 25);
grid(ax,"on");
box(ax,"off");

ylabel(ax, yLab, "Interpreter","none");
ttl = sprintf("Violin + points: %s grouped by %s", yLab, gullyVar);
if ~isempty(winsorPct)
    ttl = ttl + sprintf(" | winsor %.3g–%.3g%%", winsorPct(1), winsorPct(2));
end
title(ax, ttl, "Interpreter","none");

%% ===================== LOCAL FUNCTIONS =====================
function vn = resolveVarName(T, requested)
    requested = string(requested);
    vnames = string(T.Properties.VariableNames);
    hit = find(strcmpi(vnames, requested), 1);
    if isempty(hit)
        error("Column '%s' not found. Available columns: %s", requested, strjoin(vnames, ", "));
    end
    vn = vnames(hit);
end

function yW = winsorizeVec(y, pLo, pHi)
    yW = y(:);
    yW = yW(isfinite(yW));
    if numel(yW) < 5 || (pLo == 0 && pHi == 100)
        yW = y;
        return;
    end
    qs = prctile(yW, [pLo pHi]);
    lo = qs(1); hi = qs(2);

    yW = y(:);
    yW(yW < lo) = lo;
    yW(yW > hi) = hi;
end

function rgb = hex2rgb(hex)
    hex = string(hex);
    hex = erase(hex, "#");
    if any(strlength(hex) ~= 6)
        error("Hex colors must be 6-digit like #1f77b4.");
    end
    rgb = zeros(numel(hex), 3);
    for k = 1:numel(hex)
        rgb(k,1) = hex2dec(extractBetween(hex(k), 1, 2)) / 255;
        rgb(k,2) = hex2dec(extractBetween(hex(k), 3, 4)) / 255;
        rgb(k,3) = hex2dec(extractBetween(hex(k), 5, 6)) / 255;
    end
end


% g = categorical(upper(strtrim(string(T.Gully_Type))));
% T.Gully_Type_norm = g;  % optional: keep a normalized column
% 
% median_gully_type = groupsummary(T, "Gully_Type_norm", ["median"], "max20_2");

% 
% g = categorical(upper(strtrim(string(T.region))));
% T.region_norm = g;  % optional: keep a normalized column
% 
% median_gully_region = groupsummary(T, "region_norm", ["median"], "max20_2");
