\------ Workflow for gully topographic area ------



a) extract gully head points from erosion points shapefiles into their own shapefiles

b) make rasters of slope and drainage area (fd8 algorithm in QGIS/WBT) for all generations at 5 ft/px (1st generation resolution)



1. **arcpy\_buffer\_zonal\_drainage.py** - get drainage area stats around gully head for each lidar generation using multiple circular windows (10-px preferred)



2. **arcpy\_gully\_stats\_merg(e).py** - combine stats for each metric for each region



1. **combine\_metric\_csvs\_dod\_corrected.py** - combine into master CSV with all regions with DoD flag



3.5) **arcpy\_convert\_drainage\_area\_ft\_to\_m.py** - specific drainage area conversion (ft2/ft --> m2/m)



4. **metric\_group\_differences\_with\_stats\_robust.py** - stats w/o DoD flag



Parameters for drainage area:

  **python metric\_group\_differences\_with\_stats\_robust.py** --drainage -i master\_drainage\_area\_fd8.csv --col max20\_2 --winsor-upper 0.99 --winsor-by-region --winsor-by-type  --perm 2000 --boot 1000 --noise-frac 0.05 --logy





5\) **compare\_dod\_effects\_with\_stats\_winsor\_strat\_delt\_robust.py** - stats w/ DoD flag; rename this



**python compare\_dod\_effects\_winsor\_stratified\_robust.py** --drainage -i master\_drainage\_area\_fd8.csv --col max20\_2 --winsor-upper 0.99 --winsor-by-region --winsor-by-type --perm 2000 --perm-strata region,type\_label --boot 1000 --noise-frac 0.05

