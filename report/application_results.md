# Application results

Generated from full saved experiments; no training occurs during report generation.

Operational counts are pooled across folds within each seed, then averaged across seeds. Average precision is averaged across folds, since raw scores from different fitted models are not cross-calibrated. Scania costs are benchmark units; unit costs elsewhere count errors and have no financial interpretation.

## Pathology review

Pathology: with a 95% calibration recall target, held-out VQC recall is 95.1% and all-feature boosting recall is 93.6%. The target is not a test guarantee.

```text
                   average_precision  recall  precision  inspection_rate  cost_per_case
model                                                                                  
boost_full                    0.9870  0.9355     0.9253           0.3773         0.0527
boost_pca                     0.9814  0.9261     0.9009           0.3831         0.0656
fourier_kernel_l1             0.9901  0.9497     0.9279           0.3814         0.0463
fourier_kernel_l3             0.9819  0.9434     0.8562           0.4107         0.0803
logreg_full                   0.9922  0.9591     0.9214           0.3884         0.0463
logreg_pca                    0.9894  0.9575     0.9135           0.3907         0.0498
mlp_matched                   0.9878  0.9544     0.8402           0.4236         0.0849
qkernel_angle                 0.9901  0.9497     0.9279           0.3814         0.0463
svm_pca                       0.9871  0.9544     0.8929           0.3984         0.0598
vqc_angle                     0.9823  0.9513     0.8833           0.4013         0.0650
```

## Manufacturing inspection

Manufacturing: at 10% inspection capacity, VQC detects 11.1% of failures; all-feature boosting detects 9.7% on the chronological holdout.

```text
                   average_precision  recall  precision  inspection_rate  cost_per_case
model                                                                                  
boost_full                    0.0804  0.0972     0.0598           0.0995         0.1488
boost_pca                     0.0601  0.0278     0.0171           0.0995         0.1573
fourier_kernel_l1             0.0676  0.0972     0.0598           0.0995         0.1488
fourier_kernel_l3             0.0663  0.0556     0.0342           0.0995         0.1539
logreg_full                   0.0898  0.0694     0.0427           0.0995         0.1522
logreg_pca                    0.0720  0.1111     0.0684           0.0995         0.1471
mlp_matched                   0.0728  0.1389     0.0855           0.0995         0.1437
qkernel_angle                 0.0676  0.0972     0.0598           0.0995         0.1488
svm_pca                       0.0720  0.0556     0.0342           0.0995         0.1539
vqc_angle                     0.0710  0.1111     0.0684           0.0995         0.1471
```

## Truck fault diagnosis

Truck diagnosis: VQC cost 2645 units per 1,000 cases; all-feature boosting 704. Costs are benchmark units.

```text
                   average_precision  recall  precision  inspection_rate  cost_per_case
model                                                                                  
boost_full                    0.9148  0.9600     0.4897           0.0460         0.7040
boost_pca                     0.5921  0.7556     0.5028           0.0354         3.0410
fourier_kernel_l1             0.5733  0.7342     0.4245           0.0462         3.4048
fourier_kernel_l3             0.4737  0.6924     0.4032           0.0475         3.9165
logreg_full                   0.7988  0.9342     0.4146           0.0540         1.0919
logreg_pca                    0.5780  0.8044     0.3803           0.0697         2.7998
mlp_matched                   0.5956  0.9253     0.2774           0.0932         1.5902
qkernel_angle                 0.5733  0.7342     0.4245           0.0462         3.4048
svm_pca                       0.5184  0.7556     0.3680           0.0568         3.2552
vqc_angle                     0.5785  0.8258     0.3561           0.0796         2.6446
```

## Paired uncertainty

Intervals condition on fitted models and the observed test population. Repeated seeds are averaged within each case. SECOM uses circular blocks of 20 chronological cases; others use stratified case resampling.

```text
 dataset             model reference        policy        metric  difference  ci_low  ci_high  n_unique_cases  n_prediction_pairs                                                                                                   method
clinical        logreg_pca vqc_angle      recall95        recall      0.0063 -0.0079   0.0204             212                1707               paired_stratified_case_bootstrap; seeds averaged within case; conditional on fitted models
clinical           svm_pca vqc_angle      recall95        recall      0.0031 -0.0142   0.0189             212                1707               paired_stratified_case_bootstrap; seeds averaged within case; conditional on fitted models
clinical         boost_pca vqc_angle      recall95        recall     -0.0252 -0.0456  -0.0047             212                1707               paired_stratified_case_bootstrap; seeds averaged within case; conditional on fitted models
clinical       mlp_matched vqc_angle      recall95        recall      0.0031 -0.0126   0.0189             212                1707               paired_stratified_case_bootstrap; seeds averaged within case; conditional on fitted models
clinical     qkernel_angle vqc_angle      recall95        recall     -0.0016 -0.0173   0.0126             212                1707               paired_stratified_case_bootstrap; seeds averaged within case; conditional on fitted models
clinical fourier_kernel_l1 vqc_angle      recall95        recall     -0.0016 -0.0173   0.0126             212                1707               paired_stratified_case_bootstrap; seeds averaged within case; conditional on fitted models
clinical fourier_kernel_l3 vqc_angle      recall95        recall     -0.0079 -0.0283   0.0126             212                1707               paired_stratified_case_bootstrap; seeds averaged within case; conditional on fitted models
clinical       logreg_full vqc_angle      recall95        recall      0.0079 -0.0110   0.0267             212                1707               paired_stratified_case_bootstrap; seeds averaged within case; conditional on fitted models
clinical        boost_full vqc_angle      recall95        recall     -0.0157 -0.0377   0.0047             212                1707               paired_stratified_case_bootstrap; seeds averaged within case; conditional on fitted models
   secom        logreg_pca vqc_angle    capacity10        recall      0.0000 -0.0741   0.0833             392                1176 paired_circular_block_bootstrap; block_size=20; seeds averaged within case; conditional on fitted models
   secom           svm_pca vqc_angle    capacity10        recall     -0.0556 -0.1667   0.0317             392                1176 paired_circular_block_bootstrap; block_size=20; seeds averaged within case; conditional on fitted models
   secom         boost_pca vqc_angle    capacity10        recall     -0.0833 -0.2063   0.0139             392                1176 paired_circular_block_bootstrap; block_size=20; seeds averaged within case; conditional on fitted models
   secom       mlp_matched vqc_angle    capacity10        recall      0.0278 -0.0596   0.1111             392                1176 paired_circular_block_bootstrap; block_size=20; seeds averaged within case; conditional on fitted models
   secom     qkernel_angle vqc_angle    capacity10        recall     -0.0139 -0.1404   0.1282             392                1176 paired_circular_block_bootstrap; block_size=20; seeds averaged within case; conditional on fitted models
   secom fourier_kernel_l1 vqc_angle    capacity10        recall     -0.0139 -0.1404   0.1282             392                1176 paired_circular_block_bootstrap; block_size=20; seeds averaged within case; conditional on fitted models
   secom fourier_kernel_l3 vqc_angle    capacity10        recall     -0.0556 -0.2037   0.0667             392                1176 paired_circular_block_bootstrap; block_size=20; seeds averaged within case; conditional on fitted models
   secom       logreg_full vqc_angle    capacity10        recall     -0.0417 -0.1884   0.1250             392                1176 paired_circular_block_bootstrap; block_size=20; seeds averaged within case; conditional on fitted models
   secom        boost_full vqc_angle    capacity10        recall     -0.0139 -0.1538   0.0741             392                1176 paired_circular_block_bootstrap; block_size=20; seeds averaged within case; conditional on fitted models
  scania        logreg_pca vqc_angle workshop_cost cost_per_case      0.1552  0.0318   0.2796           16000               48000               paired_stratified_case_bootstrap; seeds averaged within case; conditional on fitted models
  scania           svm_pca vqc_angle workshop_cost cost_per_case      0.6106  0.2708   0.9233           16000               48000               paired_stratified_case_bootstrap; seeds averaged within case; conditional on fitted models
  scania         boost_pca vqc_angle workshop_cost cost_per_case      0.3965  0.1166   0.6692           16000               48000               paired_stratified_case_bootstrap; seeds averaged within case; conditional on fitted models
  scania       mlp_matched vqc_angle workshop_cost cost_per_case     -1.0544 -1.2952  -0.8087           16000               48000               paired_stratified_case_bootstrap; seeds averaged within case; conditional on fitted models
  scania     qkernel_angle vqc_angle workshop_cost cost_per_case      0.7602  0.4373   1.0711           16000               48000               paired_stratified_case_bootstrap; seeds averaged within case; conditional on fitted models
  scania fourier_kernel_l1 vqc_angle workshop_cost cost_per_case      0.7602  0.4373   1.0711           16000               48000               paired_stratified_case_bootstrap; seeds averaged within case; conditional on fitted models
  scania fourier_kernel_l3 vqc_angle workshop_cost cost_per_case      1.2719  0.9116   1.6173           16000               48000               paired_stratified_case_bootstrap; seeds averaged within case; conditional on fitted models
  scania       logreg_full vqc_angle workshop_cost cost_per_case     -1.5527 -1.8419  -1.2496           16000               48000               paired_stratified_case_bootstrap; seeds averaged within case; conditional on fitted models
  scania        boost_full vqc_angle workshop_cost cost_per_case     -1.9406 -2.2244  -1.6467           16000               48000               paired_stratified_case_bootstrap; seeds averaged within case; conditional on fitted models
```
