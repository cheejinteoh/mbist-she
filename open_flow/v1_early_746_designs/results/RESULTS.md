# Open-flow replication results (auto-generated)

Dataset: {'n_sweep': 746, 'n_bases': 26, 'n_random': 160, 'quick': False}


## area - RandomCV (mean+-SD over folds, accuracy within 10%)

            acc         mape          r2       log_mae      
           mean   std   mean   std  mean   std    mean   std
model                                                       
AdaBoost  41.43  4.73  16.01  1.26  0.84  0.04    0.16  0.01
GBR       81.76  4.03   6.20  0.75  0.98  0.01    0.06  0.01
KNN       45.85  5.58  16.81  2.62  0.85  0.05    0.16  0.02
LR        59.10  6.79  11.19  1.66  0.92  0.03    0.11  0.01
LassoCV   57.23  4.45  11.48  1.49  0.93  0.02    0.11  0.01
LightGBM  85.92  4.02   5.50  0.95  0.98  0.01    0.05  0.01
NN        61.00  4.40  11.36  1.10  0.87  0.05    0.11  0.01
PolyReg   96.65  2.12   3.00  0.36  1.00  0.00    0.03  0.00
Proposed  84.45  3.61   5.86  0.82  0.97  0.02    0.06  0.01
XGBoost   78.95  4.40   6.66  0.97  0.97  0.01    0.07  0.01


## area - GroupedCV (mean+-SD over folds, accuracy within 10%)

            acc          mape          r2       log_mae      
           mean    std   mean   std  mean   std    mean   std
model                                                        
AdaBoost  28.64   8.54  23.23  8.06  0.81  0.06    0.22  0.06
GBR       65.33  14.83   9.47  3.31  0.96  0.02    0.09  0.04
KNN       27.72   4.06  27.57  7.33  0.71  0.08    0.25  0.04
LR        53.68  10.69  12.95  3.69  0.90  0.04    0.12  0.03
LassoCV   51.44   9.49  13.27  3.52  0.90  0.04    0.12  0.02
LightGBM  69.02  15.86  10.06  4.35  0.96  0.02    0.10  0.04
NN        40.12  10.31  20.28  9.91  0.78  0.22    0.18  0.06
PolyReg   89.64   7.77   4.74  1.60  0.98  0.02    0.05  0.02
Proposed  67.69  10.57   8.88  2.90  0.95  0.03    0.09  0.02
XGBoost   53.88  14.93  13.77  5.21  0.92  0.04    0.13  0.05


## area - independent random designs

feats          model   acc  mape   r2  log_mae   n
  eng             LR 41.88 21.12 0.68     0.18 160
  eng        PolyReg 88.12  6.53 0.94     0.06 160
  eng        LassoCV 40.00 22.29 0.75     0.19 160
  eng       AdaBoost 35.00 19.34 0.84     0.19 160
  eng            GBR 64.38  8.52 0.95     0.09 160
  eng            KNN 21.25 35.71 0.78     0.30 160
  eng             NN 33.75 25.12 0.82     0.22 160
  eng        XGBoost 51.88 11.87 0.93     0.12 160
  eng       LightGBM 66.25  9.34 0.96     0.09 160
  eng       Proposed 69.38  8.04 0.97     0.08 160
  raw             LR 35.62 27.09 0.58     0.22 160
  raw        PolyReg 69.38 10.85 0.92     0.10 160
  raw        LassoCV 33.75 27.33 0.63     0.22 160
  raw       AdaBoost 25.62 26.17 0.79     0.25 160
  raw            GBR 68.75  8.68 0.99     0.09 160
  raw            KNN 17.50 37.63 0.79     0.31 160
  raw             NN 43.75 16.15 0.91     0.15 160
  raw        XGBoost 60.00 10.50 0.95     0.10 160
  raw       LightGBM 66.25 10.07 0.97     0.10 160
  raw       Proposed 65.00  9.67 0.98     0.10 160
  eng XGBoost-Optuna 70.00  8.03 0.96     0.08 160
  eng      GBR-Tuned 74.38  7.52 0.96     0.08 160


- extrapolation area largest_count_q5: n=144  Proposed acc 35.4  GBR 6.2  XGB 9.7  LR 18.1  (MAPE P 15.3)


- extrapolation area deepest_D512: n=300  Proposed acc 33.3  GBR 38.0  XGB 36.3  LR 52.7  (MAPE P 19.8)


- extrapolation area widest_W64: n=280  Proposed acc 35.0  GBR 0.4  XGB 0.7  LR 0.4  (MAPE P 17.0)


- extrapolation area most_controllers_G4: n=198  Proposed acc 76.8  GBR 52.0  XGB 60.1  LR 40.9  (MAPE P 7.2)


## area ablation (independent designs)

features removed   acc  mape   r2  log_mae   n
     eng    none 69.38  8.04 0.97     0.08 160
     eng     xgb 68.12  8.84 0.98     0.09 160
     eng    lgbm 58.13  9.96 0.96     0.10 160
     eng      nn 68.12  8.87 0.97     0.09 160
     raw    none 65.00  9.67 0.98     0.10 160
     raw     xgb 55.00 11.47 0.96     0.12 160
     raw    lgbm 64.38  9.47 0.98     0.09 160
     raw      nn 58.75 10.44 0.95     0.10 160


## area stacking modes

{
 "oof": {
  "train": {
   "acc": 94.77211796246648,
   "mape": 3.529304213178175,
   "r2": 0.9773828544980028,
   "log_mae": 0.034419667063725484,
   "n": 746
  },
  "test": {
   "acc": 69.375,
   "mape": 8.039590941570268,
   "r2": 0.969471889698834,
   "log_mae": 0.07970615314612459,
   "n": 160
  }
 },
 "insample": {
  "train": {
   "acc": 100.0,
   "mape": 0.46681401857300664,
   "r2": 0.9999125413406185,
   "log_mae": 0.004668543458914176,
   "n": 746
  },
  "test": {
   "acc": 68.75,
   "mape": 9.239422357495666,
   "r2": 0.966471662885541,
   "log_mae": 0.0878367669660897,
   "n": 160
  }
 }
}


## area convergence

{
 "best_round": 850,
 "n_rounds": 850,
 "train_rmse_end": 0.0100583271467809,
 "test_rmse_end": 0.11524200089682765,
 "test_rmse_min": 0.11524200089682765,
 "optuna_first": 0.1510827508855528,
 "optuna_best": 0.0758941384799069,
 "optuna_best_trial": 36,
 "nn_epochs": 156
}


## area ranking

{
 "sweep_spearman_mean": 0.9628271415462148,
 "sweep_spearman_min": 0.8861033575036041,
 "n_sweeps": 26,
 "set8_spearman_mean": 0.9753798273685997,
 "set8_spearman_p5": 0.9047619047619048,
 "set8_kendall_mean": 0.9358753574730033,
 "top1_in_top2": 99.4,
 "close_pair_acc": 90.22945965951146,
 "close_pairs": 1351
}


## area error by size (grouped)

   key_lo  key_hi   mape    acc    n
q                                   
0       1       9  15.44  48.00  150
1       9      14   7.93  69.13  149
2      14      18   8.04  74.50  149
3      18      23   6.53  80.54  149
4      23      48   8.53  67.11  149


## area error by size (indep)

   key_lo  key_hi   mape    acc   n
q                                  
0       1       6  12.12  46.88  32
1       6      10   6.37  87.50  32
2      10      20   6.62  81.25  32
3      20      34   6.64  75.00  32
4      34      64   8.45  56.25  32


## area R2-vs-MAPE diagnosis

{
 "eng": {
  "mape": 8.03959094157026,
  "share_worst1pct": 5.976740420956355,
  "mape_small_q1": 11.117038228601952,
  "mape_rest": 7.013775179226365,
  "r2_lin": 0.9694718896988341,
  "r2_log": 0.9848475659111825,
  "spearman_ape_y": -0.14649459927242245
 },
 "raw": {
  "mape": 9.669746627020492,
  "share_worst1pct": 7.684623080903738,
  "mape_small_q1": 13.82262660494267,
  "mape_rest": 8.285453301046436,
  "r2_lin": 0.9821418730706539,
  "r2_log": 0.9706807205290062,
  "spearman_ape_y": -0.20681340590463615
 }
}


## time - RandomCV (mean+-SD over folds, accuracy within 10%)

            acc         mape          r2       log_mae      
           mean   std   mean   std  mean   std    mean   std
model                                                       
AdaBoost   1.74  1.02  19.81  0.70  0.92  0.02    0.20  0.01
GBR       97.59  2.10   2.05  0.24  0.98  0.02    0.02  0.00
KNN       32.98  5.04  29.21  5.31  0.85  0.02    0.27  0.03
LR        36.47  6.91  23.61  3.82  0.37  1.05    0.21  0.02
LassoCV   34.45  5.73  24.50  3.50  0.18  1.55    0.22  0.02
LightGBM  94.64  1.25   2.65  0.38  0.98  0.02    0.03  0.00
NN        43.97  3.74  18.61  2.60  0.81  0.22    0.17  0.01
PolyReg   75.73  3.36   8.73  1.64  0.91  0.10    0.08  0.01
Proposed  97.99  1.06   1.97  0.31  0.99  0.01    0.02  0.00
XGBoost   98.39  1.01   1.61  0.17  0.99  0.02    0.02  0.00


## time - GroupedCV (mean+-SD over folds, accuracy within 10%)

            acc          mape            r2         log_mae      
           mean    std   mean    std   mean     std    mean   std
model                                                            
AdaBoost   1.53   1.90  20.44   1.21   0.91    0.02    0.20  0.01
GBR       96.25   2.81   2.60   0.37   0.98    0.01    0.03  0.00
KNN       16.07   5.15  47.55  14.61   0.83    0.02    0.41  0.07
LR        31.20   9.56  26.47   6.41   0.57    0.40    0.24  0.04
LassoCV   32.72  11.82  26.77   6.44   0.35    0.85    0.24  0.04
LightGBM  90.56   6.20   4.18   1.35   0.97    0.03    0.04  0.01
NN        28.91   9.09  37.75  19.72 -49.80  141.66    0.30  0.14
PolyReg   66.95   3.86  10.40   2.03   0.92    0.05    0.10  0.02
Proposed  96.77   3.00   2.65   0.54   0.99    0.01    0.03  0.01
XGBoost   97.68   1.46   2.39   0.46   0.99    0.01    0.02  0.00


## time - independent random designs

feats          model   acc  mape   r2  log_mae   n
  eng             LR 19.38 45.23 0.43     0.34 160
  eng        PolyReg 46.88 17.98 0.90     0.17 160
  eng        LassoCV 18.12 44.87 0.51     0.34 160
  eng       AdaBoost  2.50 20.39 0.93     0.20 160
  eng            GBR 93.12  2.83 0.99     0.03 160
  eng            KNN 14.37 45.81 0.83     0.40 160
  eng             NN 43.12 18.55 0.91     0.17 160
  eng        XGBoost 96.88  2.56 0.99     0.03 160
  eng       LightGBM 86.88  5.24 0.96     0.05 160
  eng       Proposed 95.00  2.67 0.99     0.03 160
  raw             LR 19.38 49.29 0.45     0.35 160
  raw        PolyReg 39.38 20.95 0.93     0.18 160
  raw        LassoCV 19.38 48.76 0.66     0.35 160
  raw       AdaBoost 14.37 49.61 0.60     0.45 160
  raw            GBR 34.38 15.10 0.97     0.15 160
  raw            KNN 11.25 64.81 0.63     0.51 160
  raw             NN 21.88 34.13 0.74     0.30 160
  raw        XGBoost 53.75 10.61 0.97     0.10 160
  raw       LightGBM 53.12 12.81 0.97     0.12 160
  raw       Proposed 45.00 13.87 0.94     0.13 160
  eng XGBoost-Optuna 94.38  2.58 0.98     0.03 160
  eng      GBR-Tuned 91.88  2.48 0.97     0.02 160


- extrapolation time largest_count_q5: n=144  Proposed acc 86.1  GBR 84.7  XGB 84.7  LR 10.4  (MAPE P 4.9)


- extrapolation time deepest_D512: n=300  Proposed acc 24.3  GBR 87.0  XGB 22.0  LR 0.0  (MAPE P 15.8)


- extrapolation time widest_W64: n=280  Proposed acc 97.5  GBR 97.1  XGB 96.8  LR 6.1  (MAPE P 3.0)


- extrapolation time most_controllers_G4: n=198  Proposed acc 97.5  GBR 100.0  XGB 99.0  LR 35.4  (MAPE P 3.6)


## time ablation (independent designs)

features removed   acc  mape   r2  log_mae   n
     eng    none 95.00  2.67 0.99     0.03 160
     eng     xgb 86.88  5.24 0.96     0.05 160
     eng    lgbm 96.88  2.56 0.99     0.03 160
     raw    none 45.00 13.87 0.94     0.13 160
     raw     xgb 53.12 12.81 0.97     0.12 160
     raw    lgbm 53.75 10.61 0.97     0.10 160


## time stacking modes

{
 "oof": {
  "train": {
   "acc": 100.0,
   "mape": 0.963950113106383,
   "r2": 0.9994732128828026,
   "log_mae": 0.009585408036278116,
   "n": 746
  },
  "test": {
   "acc": 95.0,
   "mape": 2.670968370218434,
   "r2": 0.985547330326433,
   "log_mae": 0.026271503270187894,
   "n": 160
  }
 },
 "insample": {
  "train": {
   "acc": 99.46380697050938,
   "mape": 0.6415004776866224,
   "r2": 0.9986404217159353,
   "log_mae": 0.006383713231150943,
   "n": 746
  },
  "test": {
   "acc": 94.375,
   "mape": 2.859866353050645,
   "r2": 0.9861766413957966,
   "log_mae": 0.028204280590173315,
   "n": 160
  }
 }
}


## time convergence

{
 "best_round": 719,
 "n_rounds": 719,
 "train_rmse_end": 0.00652479105035184,
 "test_rmse_end": 0.04234693062721511,
 "test_rmse_min": 0.04234693062721511,
 "optuna_first": 0.16906408999087974,
 "optuna_best": 0.0200391384146312,
 "optuna_best_trial": 47,
 "nn_epochs": 500
}


## time ranking

{
 "sweep_spearman_mean": 0.977016669235356,
 "sweep_spearman_min": 0.9524725230703021,
 "n_sweeps": 26,
 "set8_spearman_mean": 0.9934168038950216,
 "set8_spearman_p5": 0.9759000729485332,
 "set8_kendall_mean": 0.9816263911708122,
 "top1_in_top2": 99.75,
 "close_pair_acc": 99.58100558659217,
 "close_pairs": 716
}


## time error by size (grouped)

   key_lo   key_hi  mape     acc    n
q                                    
0    64.0    512.0  2.94   97.33  150
1   512.0   1024.0  2.28   98.66  149
2  1024.0   2048.0  2.73   98.66  149
3  2048.0   3584.0  1.72  100.00  149
4  3584.0  23552.0  4.20   87.25  149


## time error by size (indep)

   key_lo   key_hi  mape     acc   n
q                                   
0    64.0    384.0  2.86   96.88  32
1   448.0    768.0  1.55  100.00  32
2   768.0   1792.0  1.72  100.00  32
3  1792.0   4096.0  1.74  100.00  32
4  4096.0  16384.0  5.49   78.12  32


## time R2-vs-MAPE diagnosis

{
 "eng": {
  "mape": 2.6709683702184286,
  "share_worst1pct": 11.412201472082105,
  "mape_small_q1": 2.8808745497422144,
  "mape_rest": 2.598647753743847,
  "r2_lin": 0.9855473303264332,
  "r2_log": 0.9986589111749855,
  "spearman_ape_y": 0.11925633105261922
 },
 "raw": {
  "mape": 13.865508380710162,
  "share_worst1pct": 5.396940966137097,
  "mape_small_q1": 16.24247290660195,
  "mape_rest": 13.046554216327277,
  "r2_lin": 0.9408166269151432,
  "r2_log": 0.9826236486890959,
  "spearman_ape_y": -0.12212529697519847
 }
}


## Area/time trade-off over controller count

 base  n_G  area_dir_ok  time_dir_ok  sp_area  sp_time  pareto_agree
    0    4        False         True    0.738    1.000          True
    1    4        False         True    0.800    1.000          True
    2    4        False         True    0.800    1.000          True
    3    4         True         True    0.949    1.000          True
    4    4         True         True    1.000    1.000          True
    5    4         True         True    1.000    1.000          True
    6    4         True         True    1.000    1.000          True
    7    4         True         True    1.000    1.000          True
    8    4         True         True    1.000    1.000          True
    9    4         True         True    1.000    1.000          True
   10    4        False         True    0.800    1.000          True
   11    4        False         True    0.800    1.000          True
   12    4         True         True    1.000    1.000          True
   13    4         True         True    1.000    1.000          True
   14    4         True         True    1.000    0.949          True
   15    4        False         True    0.800    1.000          True
   16    4        False         True    0.400    1.000          True
   17    4         True         True    1.000    1.000          True
   18    4         True         True    1.000    1.000          True
   19    4         True         True    1.000    1.000          True
   20    4         True         True    1.000    1.000          True
   21    4         True         True    1.000    1.000          True
   22    4        False         True    0.800    1.000          True
   23    4        False         True   -0.800    1.000          True
   24    4        False         True   -0.775    0.949         False
   25    4        False         True    0.800    0.949          True
