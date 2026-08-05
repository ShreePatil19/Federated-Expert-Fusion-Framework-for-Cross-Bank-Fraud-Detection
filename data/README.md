# Datasets

All datasets are gitignored. Download and place them in this directory before running experiments.

## ULB Credit Card Fraud

- **Source**: [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **File**: `creditcard.csv`
- **Size**: ~150 MB
- 284,807 transactions, 492 fraudulent (0.17%)
- 28 PCA-transformed features (V1-V28) + Amount + Time

```bash
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/ --unzip
```

## IBM AML (Anti-Money Laundering)

- **Variants**: HI-Small, HI-Medium, HI-Large, LI-Large
- Place each variant's CSV in `data/ibm_aml/`

## SAML

- Place dataset files in `data/saml/`

## Directory layout after download

```
data/
+-- creditcard.csv
+-- ibm_aml/
|   +-- hi_small.csv
|   +-- hi_medium.csv
|   +-- hi_large.csv
|   +-- li_large.csv
+-- saml/
    +-- <saml files>
```
