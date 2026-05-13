%% gully_type_violin_DoDsplit_blue_orange_MATLAB2023a.m
% MATLAB 2023a: Split violin plots by Gully_Type AND DoD (Y/N), with points.
%
% DoD logic:
%   - Columns: DoD_2_1 and DoD_3_2
%   - If either column is "Y"/"y" OR "P"/"p", then DoD = "Y"; else "N"
%
% Visual encoding (per your request):
%   - DoD = N  -> BLUE (same for all gully types)
%   - DoD = Y  -> ORANGE (same for all gully types)
%   - X-axis groups are still Gully_Type
%   - Two violins per gully type: N (left) and Y (right)
%   - Median drawn LAST (foreground)

clear; close all; clc;

%% ===================== USER SETTINGS =====================
csvPath  = "Y:\kentucky_gully_stats\all_datasets\Drainage_area_fd8\all_datasets_drainage_area_fd8_m.csv";   % <-- EDIT
gullyVar = "region";         % <-- EDIT if different
valueVar = "max20_2";                   % <-- numeric column to plot; "" auto-detect if only 1 numeric col

dodVar21 = "DoD_2_1";
dodVar32 = "DoD_3_2";

% Winsorization percentiles [low high]. Set [] to disable.
winsorPct = [0.1 99.9];          % <-- EDIT
winsorizeByGullyType = true;     % winsorize within each Gully_Type (shared clipping for N/Y within type)

% Plot on log(y) by default
useLog = true;
logMode = "log10";                 % "log" or "log10"
nonpositivePolicy = "clip";      % "clip" or "drop"
forceNonnegativePreLog = true;

% Stable group order (recommended). Must match canonical form (UPPERCASE default here).
% desiredOrder = ["BO", "FILL", "TOE", "DRAINAGE", "SIDE", "ROAD"];
desiredOrder = ["DEMOCRAT", "HIPPO", "JAMBOREE", "NAPIER", "ROWDY", "RURAL", "TIPTOP"];
% Example:
% desiredOrder = ["BO","BF","CF","DF","EF","OF"]';

% Two fixed DoD colors (EDIT if you want different shades)
blueHex   = "#1f77b4";  % DoD = N
orangeHex = "#ff7f0e";  % DoD = Y

% Geometry / aesthetics
dodOffset      = 0.26;
halfWidth      = 0.22;
kdeN           = 900;
violinAlpha    = 0.22;
ptSize         = 14;
ptAlpha        = 0.55;
edgeAlpha      = 0.12;
maxPointsPerCell = inf;

% Foreground median styling (drawn last)
medianLineWidth  = 2.5;
medianColor      = "k";
medianMarker     = "o";   % "" to disable
medianMarkerSize = 5;

%% ===================== READ + VALIDATE =====================
T = readtable(csvPath, "PreserveVariableNames", true);

gullyVar = resolveVarName(T, gullyVar);
dodVar21 = resolveVarName(T, dodVar21);
dodVar32 = resolveVarName(T, dodVar32);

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

yRaw   = T.(valueVar);
gRaw   = T.(gullyVar);
d21Raw = T.(dodVar21);
d32Raw = T.(dodVar32);

%% ===================== CANONICALIZE GULLY TYPE =====================
gStr = upper(strtrim(string(gRaw)));
badG = (gStr == "") | ismissing(gStr) | matches(gStr, ["NA","N/A","NULL","NONE"], "IgnoreCase", true);
gStr(badG) = missing;

%% ===================== BUILD DoD (Y/N) =====================
d21 = upper(strtrim(string(d21Raw)));
d32 = upper(strtrim(string(d32Raw)));

isY = ismember(d21, ["Y","P"]) | ismember(d32, ["Y","P"]);
DoD = repmat("N", height(T), 1);
DoD(isY) = "Y";
DoD = categorical(DoD, ["N","Y"], "Ordinal", true);

%% ===================== FILTER / CLEAN NUMERIC =====================
mask = isfinite(yRaw) & ~ismissing(gStr);
y = yRaw(mask);
gStr = gStr(mask);
DoD = DoD(mask);

if isempty(y), error("No finite numeric values after filtering missing groups."); end

if forceNonnegativePreLog
    tol = max(1e-12, 1e-10 * max(1, max(abs(y))));
    smallNeg = (y < 0) & (y > -tol);
    y(smallNeg) = 0;

    trueNeg = (y < 0);
    if any(trueNeg)
        warning("Dropping %d negative values (min=%g) with forceNonnegativePreLog=true.", nnz(trueNeg), min(y(trueNeg)));
        y(trueNeg) = [];
        gStr(trueNeg) = [];
        DoD(trueNeg) = [];
    end
end

%% ===================== WINSORIZATION (PRE-LOG) =====================
if ~isempty(winsorPct)
    if numel(winsorPct) ~= 2 || winsorPct(1) < 0 || winsorPct(2) > 100 || winsorPct(1) >= winsorPct(2)
        error("winsorPct must be [low high] with 0 <= low < high <= 100, or [] to disable.");
    end

    if winsorizeByGullyType
        [uG, ~, gi] = unique(gStr);
        yW = y;
        for k = 1:numel(uG)
            idx = (gi == k);
            yW(idx) = winsorizeVec(y(idx), winsorPct(1), winsorPct(2));
        end
        y = yW;
    else
        y = winsorizeVec(y, winsorPct(1), winsorPct(2));
    end

    if forceNonnegativePreLog
        y(y < 0 & y > -1e-12) = 0;
        keep = y >= 0;
        y = y(keep);
        gStr = gStr(keep);
        DoD = DoD(keep);
    end
end

%% ===================== LOG TRANSFORM (DEFAULT ON) =====================
if useLog
    yPos = y(isfinite(y) & y > 0);
    if isempty(yPos)
        error("useLog=true but no positive values exist in '%s'.", valueVar);
    end

    posFloor = max(min(yPos) * 0.5, realmin('double'));

    switch lower(nonpositivePolicy)
        case "clip"
            y(y <= 0) = posFloor;
        case "drop"
            keep = y > 0;
            y = y(keep);
            gStr = gStr(keep);
            DoD = DoD(keep);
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

%% ===================== CATEGORICAL GULLY TYPES =====================
if ~isempty(desiredOrder)
    desiredOrder = desiredOrder(:);
    g = categorical(gStr, desiredOrder, "Ordinal", true);
else
    g = categorical(gStr);
end

cats = categories(g);
nG   = numel(cats);

%% ===================== COLORS =====================
cN = hex2rgb(blueHex);    % DoD=N
cY = hex2rgb(orangeHex);  % DoD=Y

%% ===================== PLOT =====================
if exist("ksdensity","file") ~= 2
    error("ksdensity not found. Install Statistics and Machine Learning Toolbox.");
end

figure("Color","w");
ax = axes(); hold(ax,"on");

medN = nan(nG,1);
medY = nan(nG,1);

for i = 1:nG
    thisCat = cats{i};

    yiN = yPlot(g == thisCat & DoD == "N"); yiN = yiN(:); yiN = yiN(isfinite(yiN));
    yiY = yPlot(g == thisCat & DoD == "Y"); yiY = yiY(:); yiY = yiY(isfinite(yiY));

    xN = i - dodOffset;
    xY = i + dodOffset;

    medN(i) = drawViolinAndPoints(ax, yiN, xN, cN, halfWidth, kdeN, violinAlpha, ptSize, ptAlpha, edgeAlpha, maxPointsPerCell);
    medY(i) = drawViolinAndPoints(ax, yiY, xY, cY, halfWidth, kdeN, violinAlpha, ptSize, ptAlpha, edgeAlpha, maxPointsPerCell);
end

% Foreground median indicators (draw last)
for i = 1:nG
    xN = i - dodOffset;
    xY = i + dodOffset;

    if isfinite(medN(i))
        plot(ax, [xN-halfWidth xN+halfWidth], [medN(i) medN(i)], "-", "Color", medianColor, "LineWidth", medianLineWidth);
        if strlength(string(medianMarker)) > 0
            plot(ax, xN, medN(i), medianMarker, "MarkerSize", medianMarkerSize, ...
                "MarkerFaceColor", medianColor, "MarkerEdgeColor", medianColor);
        end
    end

    if isfinite(medY(i))
        plot(ax, [xY-halfWidth xY+halfWidth], [medY(i) medY(i)], "-", "Color", medianColor, "LineWidth", medianLineWidth);
        if strlength(string(medianMarker)) > 0
            plot(ax, xY, medY(i), medianMarker, "MarkerSize", medianMarkerSize, ...
                "MarkerFaceColor", medianColor, "MarkerEdgeColor", medianColor);
        end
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

yl = ylim(ax);
for i = 1:(nG-1)
    xSep = i + 0.5;  % boundary between groups
    line(ax, [xSep xSep], yl, "LineStyle", ":", "Color", [0 0 0 0.15], "LineWidth", 1.0);
end


ttl = sprintf("Split violins by DoD (Blue=N, Orange=Y): %s grouped by %s", yLab, gullyVar);
if ~isempty(winsorPct)
    ttl = ttl + sprintf(" | winsor %.3g–%.3g%%", winsorPct(1), winsorPct(2));
end
title(ax, ttl, "Interpreter","none");

% Simple legend
hN = plot(ax, NaN, NaN, "s", "MarkerFaceColor", cN, "MarkerEdgeColor", "none");
hY = plot(ax, NaN, NaN, "s", "MarkerFaceColor", cY, "MarkerEdgeColor", "none");
legend(ax, [hN hY], ["DoD = N" "DoD = Y"], "Location", "best");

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
    if strlength(hex) == 6
        rgb = [hex2dec(extractBetween(hex,1,2)), hex2dec(extractBetween(hex,3,4)), hex2dec(extractBetween(hex,5,6))] / 255;
    else
        error("Hex colors must be 6-digit like #1f77b4.");
    end
end

function med = drawViolinAndPoints(ax, yi, x0, colorRGB, halfWidth, kdeN, violinAlpha, ptSize, ptAlpha, edgeAlpha, maxPts)
    med = NaN;
    yi = yi(:);
    yi = yi(isfinite(yi));
    if isempty(yi), return; end
    med = median(yi, "omitnan");

    % Visual-only downsampling
    if isfinite(maxPts) && numel(yi) > maxPts
        idx = randperm(numel(yi), maxPts);
        yiPts = yi(idx);
    else
        yiPts = yi;
    end

    % Degenerate: no KDE
    if numel(yi) < 2 || numel(unique(yi)) == 1
        w0 = halfWidth * 0.12;
        patch(ax, [x0-w0 x0+w0 x0+w0 x0-w0], [med-1e-6 med-1e-6 med+1e-6 med+1e-6], colorRGB, ...
            "EdgeColor","none", "FaceAlpha", violinAlpha);
        scatter(ax, x0*ones(size(yiPts)), yiPts, ptSize, "filled", ...
            "MarkerFaceColor", colorRGB, "MarkerFaceAlpha", ptAlpha, ...
            "MarkerEdgeColor", "k", "MarkerEdgeAlpha", edgeAlpha);
        return;
    end

    loData = min(yi);
    hiData = max(yi);
    if loData == hiData
        loData = loData - 1e-6;
        hiData = hiData + 1e-6;
    end
    pad = max(50*eps(hiData), 1e-6 * max(1, hiData - loData));
    xi = linspace(loData, hiData + pad, kdeN);

    % KDE (no finite numeric Support to avoid strict mvksdensity support errors)
    f = ksdensity(yi, xi);
    if all(f == 0) || any(~isfinite(f)), return; end

    f = f ./ max(f);
    w = f * halfWidth;

    X = [x0 - w, fliplr(x0 + w)];
    Y = [xi,     fliplr(xi)];
    patch(ax, X, Y, colorRGB, "EdgeColor","none", "FaceAlpha", violinAlpha);

    wAtY = interp1(xi, w, yiPts, "linear", 0);
    jitter = (rand(size(yiPts)) - 0.5) .* 2 .* wAtY;
    scatter(ax, x0 + jitter, yiPts, ptSize, "filled", ...
        "MarkerFaceColor", colorRGB, "MarkerFaceAlpha", ptAlpha, ...
        "MarkerEdgeColor", "k", "MarkerEdgeAlpha", edgeAlpha);
end
