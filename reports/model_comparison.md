| Model               | Strategy      |   Accuracy |   Precision |   Recall |    F1 |   PR-AUC |   ROC-AUC |
|:--------------------|:--------------|-----------:|------------:|---------:|------:|---------:|----------:|
| Always 'not fraud'  | -             |      0.998 |       0.000 |    0.000 | 0.000 |    0.002 |     0.500 |
| Logistic Regression | No fix        |      0.999 |       0.850 |    0.515 | 0.642 |    0.713 |     0.968 |
| Logistic Regression | Class weights |      0.974 |       0.057 |    0.899 | 0.107 |    0.669 |     0.975 |
| Logistic Regression | Undersampling |      0.956 |       0.034 |    0.889 | 0.066 |    0.317 |     0.963 |
| Logistic Regression | SMOTE         |      0.974 |       0.056 |    0.879 | 0.104 |    0.675 |     0.973 |
| Random Forest       | No fix        |      0.999 |       0.922 |    0.717 | 0.807 |    0.810 |     0.950 |
| Random Forest       | Class weights |      0.999 |       0.922 |    0.717 | 0.807 |    0.810 |     0.962 |
| Random Forest       | Undersampling |      0.974 |       0.057 |    0.879 | 0.107 |    0.697 |     0.976 |
| Random Forest       | SMOTE         |      0.999 |       0.865 |    0.778 | 0.819 |    0.803 |     0.961 |