# credit-default.csv.gz

**Default of Credit Card Clients**, I-Cheng Yeh (2009). UCI Machine Learning Repository,
<https://doi.org/10.24432/C55S3H>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Paper: Yeh, I-Cheng, and Che-hui Lien. "The comparisons of data mining techniques for the
predictive accuracy of probability of default of credit card clients." *Expert Systems with
Applications* 36.2 (2009): 2473-2480. <https://doi.org/10.1016/j.eswa.2007.12.020>

This copy comes from the version TabArena curated on OpenML
([data id 46919](https://www.openml.org/d/46919),
`dataset_46919.pq`, SHA-256 `b49c5ab1e36de1a512f30523be95e996070327acf79d503745686bcdf2fc6e77`).

Changes: SEX, EDUCATION and MARRIAGE are written as integer codes, and the target
`DefaultOnPaymentNextMonth` ("No"/"Yes") is renamed `default_next_month` (0/1). Rows and
their order are unchanged. 30,000 rows, 23 features, 22.1% positive.

`scripts/vendor_dataset.py` rebuilds this file byte for byte (SHA-256
`e39d4adc9e616df9ff30e9bbb80e3bf22101564fe598822adc91fd561169f3d2`).
