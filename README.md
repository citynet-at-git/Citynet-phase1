# CityNet • maintenance candidate

Base snapshot [840c8088adef](https://github.com/citynet-at-git/Citynet-phase1/tree/840c8088adef08746adf93801b7e13bb80da38d2). This copy is a revision for future analyses. Historical scores are not expected outputs. Model checkpoints, dispatch requests, dated traffic indices and the precise historical training environment are not supplied. No raw data are bundled.

Use Python 3.12, NumPy 2.3.5, SciPy, scikit-learn, Matplotlib and PyTorch 2.6 CPU. Use a clean checkout. Do not run with Python -O. Use only trusted checkpoints.

The processed archive was linked on [Google Drive](https://drive.google.com/file/d/1ywJpHcOcov09l_eMIhzrDkNvj6b4nzJa/view?usp=sharing) and [Baidu](https://pan.baidu.com/s/1Cm-lyV1csZwgN_RQYKBAHg) (city). Check all third-party terms before reuse. Arrays are aggregated. Pickup is served activity. The idle series is an index. The archive does not establish a start date for speed arrays.

## Standalone checks

    python flat.py data.zip arrays
    python safe_reference.py arrays regional.csv
    python speed_reference.py arrays links.csv

Use empty output paths. Only the archived release matching the pinned checksum is accepted. Regional rows use the intersection of valid cells and windows, with five lags. The reference uses all eligible targets, a 70/15/15 split by forecast time, a train-only scale and uncapped outcomes. The restricted block still has an external validation period. The link check scores only observed targets with history, separately by horizon. Original speed experiments used different handling of zero and missing values. code2/run_traffic.py is a legacy script only and does not implement the observed-only protocol.

## Training entry points

For the old directory layout see the pinned repository. Use the original nested dataset root as DATA. For four cities, run the supplied roads.py using the archive and flat arrays, then put the resulting *_grid_edges_main.npz files in DATA/road/. Use the regenerated grid edges only in new analyses. No regional line file exists for Chengdu or Xi'an. The graph entry adds self-loops to their empty line graph.

    python roads.py data.zip arrays --out roads
    python code1/run.py -p DATA -n chengdu -s inflow -m LR -t 3
    python code2/run.py -p DATA -n cd -m GCN -u 2 -b 32 --epochs 1

The last command is a smoke test. The grid scripts use long city names, the graph scripts use two-letter codes. The updated regional training paths use five consecutive lags, no weather, no dynamic clipping and training-range scaling. They retain the original grid endpoint rule (the last possible target is omitted). The separate standalone reference includes that target. Static POI preprocessing is distinct from dynamic series scaling. The LR entry uses alpha 0.01. The regional graph models use separate branches and test after validation selection. Archived graphs, historical data cleaning and the original model states are not reconstructed by these changes.

Transfer requires a trusted source LSTM with the same channel order, scale convention and lag setup. Set -s all -m LSTM -w 0 -t 3, --source and --target (long names), --source-path, -a finetune or -a regiontrans. The latter also requires a POI dictionary and --loss-w 0.01. The loading checks cover parameter and buffer values before training, 4→3 channel selection by lag, and invalid weights. Neither the checks nor a successful training run authenticate historical results. Unsupported configurations are outside the tested scope.

## Dataset architecture
```
citynet-phase1-data
│
└───mask
│   │   mask_{$cname}.npy               #Spatiotemporal masks to invalidate regions with scarce data in various ML tasks
│   
└───poi
|   │   poi_vectors_{$cname}.npy         #Processed POI vectors
│   
└───road
|   │   {$cname}_conn_none.npy          # Region-wise road connectivity
|   │   {$cname}_conn.npy               # Region-wise road connectivity without road-type as ‘None’
|   │   {$cname}_road.npy               # Details of all roads in city, including type and corner coordinates
│   
└───taxi
│   └───inflow
│       │   inflow_arr_{$cname}.npy     # Processed region-based inflow data
│   └───outflow
│       │   outflow_arr_{$cname}.npy    # Processed region-based outflow data
│   └───demand
│       │   {$cname}demand.npy          # Processed region-based pick-up data
│   └───supply
│       │   {$cname}supply.npy          # Processed region-based idle-driving time data
│   
└───weather
|   │   Weather_clean_{$full_cname}.csv # Raw meteorology log
|   │   weather_{$cname}.npy            # Processed city-based weather data
│   
└───traffic_speed
│   └───{$cname}
│       │   {$cname}_adj.npy            # Adjacency matrix of roads
│       │   {$cname}_id_arr.npy         # Road-id array
│       │   {$cname}_speed.npy          # History of road speed
```

The diagram shows the union of available files. No idle series is supplied for Chengdu or Xi’an. Numeric arrays can be loaded with np.load(path, allow_pickle=False). Use roads.py only on the verified archive for structural road data.
