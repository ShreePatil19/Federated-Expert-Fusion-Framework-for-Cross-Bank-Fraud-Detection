# Seed-42 FL + MoE Benchmark - Synthesis

**Scope.** SINGLE SEED (42). Results are complete across 3 datasets x 3 Dirichlet alphas x 11 strategies (4 FL + 3 ML + 4 MoE). No cross-seed variance or significance is reported here - the Friedman test below uses the 9 (dataset, alpha) conditions as blocks, which is valid with one seed but is a *within-condition* ranking, not a seed-variance claim.

## 0. Cross-run reproducibility (determinism check)

- Seed-42 cells identical across all three saved runs (FIXED / RESUME / earlier): **9/9**.

```
          cell fixed_md5 resume_md5 toplevel_md5  identical
 ibm_alpha0.05  6dc6584a   6dc6584a     6dc6584a       True
  ibm_alpha0.1  fad7a59a   fad7a59a     fad7a59a       True
  ibm_alpha0.5  55a78de8   55a78de8     55a78de8       True
saml_alpha0.05  ac069b15   ac069b15     ac069b15       True
 saml_alpha0.1  b4fb7859   b4fb7859     b4fb7859       True
 saml_alpha0.5  8ffa1ee4   8ffa1ee4     8ffa1ee4       True
 ulb_alpha0.05  15a8da7e   15a8da7e     15a8da7e       True
  ulb_alpha0.1  476fc8ca   476fc8ca     476fc8ca       True
  ulb_alpha0.5  53a40ae1   53a40ae1     53a40ae1       True
```

## 1. Winners per condition

```
dataset  alpha best_auprc_strategy  best_auprc best_auprc_family best_mcc_strategy  best_mcc  n_banks_with_fraud  total_test_fraud
    IBM   0.05            catboost      0.0470                ML            persfl    0.0759                   2              1561
    IBM   0.10                lgbm      0.0489                ML              lgbm    0.0698                   2              1560
    IBM   0.50  moe_typology_aware      0.0556               MoE           fednova    0.1173                   4              1561
   SAML   0.05                 xgb      0.0551                ML          catboost    0.0313                   2              1697
   SAML   0.10                lgbm      0.0638                ML   moe_performance    0.1122                   4              1699
   SAML   0.50                 xgb      0.2167                ML              lgbm    0.0455                   4              1699
    ULB   0.05                 xgb      0.2037                ML            fedavg    0.2107                   1                52
    ULB   0.10              fedavg      0.4370                FL           fedprox    0.4386                   3                52
    ULB   0.50              fedavg      0.7713                FL           fednova    0.8163                   4                52
```

## 2. AUPRC by dataset x alpha x strategy

```
strategy       catboost  fedavg  fednova  fedprox    lgbm  moe_confidence  moe_performance  moe_static  moe_typology_aware  persfl     xgb
dataset alpha                                                                                                                             
IBM     0.05     0.0470  0.0261   0.0211   0.0306  0.0468          0.0290           0.0303      0.0293              0.0291  0.0460  0.0438
        0.10     0.0451  0.0195   0.0070   0.0193  0.0489          0.0265           0.0283      0.0269              0.0274  0.0208  0.0475
        0.50     0.0447  0.0457   0.0404   0.0428  0.0493          0.0483           0.0483      0.0484              0.0556  0.0404  0.0436
SAML    0.05     0.0550  0.0522   0.0136   0.0521  0.0544          0.0183           0.0259      0.0210              0.0287  0.0524  0.0551
        0.10     0.0627  0.0574   0.0134   0.0267  0.0638          0.0360           0.0555      0.0392              0.0607  0.0302  0.0636
        0.50     0.2159  0.2000   0.2129   0.2040  0.2148          0.2021           0.2032      0.2025              0.2098  0.2027  0.2167
ULB     0.05     0.1958  0.1964   0.1962   0.1924  0.2009          0.2025           0.2024      0.2025              0.2024  0.1999  0.2037
        0.10     0.3201  0.4370   0.3390   0.3756  0.3312          0.3625           0.3635      0.3625              0.3634  0.3521  0.3550
        0.50     0.6346  0.7713   0.7482   0.7502  0.6722          0.7679           0.7679      0.7679              0.7679  0.7542  0.6160
```

## 3. Friedman mean-rank across the 9 conditions (1 = best)

Per strategy (AUPRC):

```
strategy
lgbm                  4.11
xgb                   4.11
moe_typology_aware    4.67
moe_performance       5.17
catboost              5.44
moe_static            5.83
fedavg                6.22
moe_confidence        6.67
persfl                7.06
fedprox               7.33
fednova               9.39
```

Friedman chi2 (AUPRC) = 20.303, df = 10, p = 0.0265 (scipy stat=20.458, p=0.0252).

Per FAMILY (mean of member ranks, AUPRC):

```
family
ML     4.56
MoE    5.58
FL     7.50
```

Per strategy (MCC):

```
strategy
lgbm                  3.94
moe_typology_aware    5.06
fedavg                5.33
moe_performance       5.72
persfl                6.00
fedprox               6.44
catboost              6.44
xgb                   6.50
fednova               6.78
moe_static            6.89
moe_confidence        6.89
```

Friedman chi2 (MCC) = 6.929, p = 0.7321.

## 4. FL differentiation (warm_start fix verification)

- Conditions where the 4 FL strategies produce DISTINCT AUPRC (std > 0): **9/9**. Byte-identical FL outputs (the old bug) would give std = 0.

```
dataset  alpha  fl_auprc_min  fl_auprc_max  fl_auprc_std  distinct
    IBM   0.05        0.0211        0.0460       0.01076      True
    IBM   0.10        0.0070        0.0208       0.00647      True
    IBM   0.50        0.0404        0.0457       0.00252      True
   SAML   0.05        0.0136        0.0524       0.01932      True
   SAML   0.10        0.0134        0.0574       0.01846      True
   SAML   0.50        0.2000        0.2129       0.00559      True
    ULB   0.05        0.1924        0.1999       0.00306      True
    ULB   0.10        0.3390        0.4370       0.04344      True
    ULB   0.50        0.7482        0.7713       0.01052      True
```

## 5. Heterogeneity (alpha) effect - best AUPRC per dataset

```
alpha      0.05    0.10    0.50
dataset                        
IBM      0.0470  0.0489  0.0556
SAML     0.0551  0.0638  0.2167
ULB      0.2037  0.4370  0.7713
```

(alpha up = more IID. Best AUPRC rises with alpha on every dataset.)

## 6. Federation collaboration gain (FL collab_gain per cell)

```
strategy       fedavg  fednova  fedprox  persfl
dataset alpha                                  
IBM     0.05  -0.0125  -0.0150  -0.0079 -0.0049
        0.10  -0.0197  -0.0359  -0.0206 -0.0247
        0.50  -0.0117  -0.0054  -0.0129 -0.0237
SAML    0.05  -0.0068  -0.0163  -0.0063 -0.0076
        0.10   0.0600  -0.0119  -0.0088 -0.0006
        0.50  -0.0144  -0.0095  -0.0094 -0.0121
ULB     0.05  -0.0005  -0.0072  -0.0028 -0.0009
        0.10  -0.0393  -0.0379   0.0563 -0.0087
        0.50   0.0927   0.1549   0.1081  0.1274
```
