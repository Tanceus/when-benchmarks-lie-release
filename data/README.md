# Data

Three public datasets from the UCI Machine Learning Repository. Each dataset page states a
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
licence (checked 24 December 2026). The MIT licence of this repository does not cover them.

| File | Dataset | Content | Changes |
|---|---|---|---|
| `uci_parkinsons.csv` | [Parkinsons Telemonitoring](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring) | 5,875 recordings, 42 patients | `parkinsons_updrs.data`, renamed |
| `sakar_extracted/pd_speech_features.csv` | [Parkinson's Disease Classification](https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification) | 756 recordings, 252 speakers | none, unpacked from the archive |
| `sakar_external.csv` | derived from the file above | 13 shared features and the label | columns selected and renamed |
| `kaggle_download/parkinsons.data` | [Parkinsons](https://archive.ics.uci.edu/dataset/174/parkinsons) (called Oxford/Kaggle in the paper) | 195 recordings, 32 speaker codes | none, obtained through Kaggle |
| `external_dataset_2.csv` | derived from the file above | 13 shared features and the label | columns selected and renamed |

## Credit

- A. Tsanas and M. Little (2009). Parkinsons Telemonitoring [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5ZS3N
- C. Sakar, G. Serbes, A. Gunduz, H. Nizam, and B. Sakar (2018). Parkinson's Disease Classification [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MS4X
- M. Little (2007). Parkinsons [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C59C74

The authors of the first and third dataset also ask users to cite:

- A. Tsanas, M. A. Little, P. E. McSharry, and L. O. Ramig, "Accurate telemonitoring of Parkinson's disease progression by noninvasive speech tests," IEEE Trans. Biomed. Eng., 57(4):884-893, 2010.
- M. A. Little, P. E. McSharry, E. J. Hunter, J. Spielman, and L. O. Ramig, "Suitability of dysphonia measurements for telemonitoring of Parkinson's disease," IEEE Trans. Biomed. Eng., 56(4):1015-1022, 2009.

## SHA-256

```
f2c7d5025dec4e92e7feae367a5f7ccf58789a10ac6b54bdf15976c599f9dd39  uci_parkinsons.csv
9495d1100beaa24005ea951d4b6588186091de4c21cc45009b027f38f699b8ab  sakar_extracted/pd_speech_features.csv
cd2bbc0fda811133a840d26cd364677f20548acc891a6e1cd3d4f7c152842dee  sakar_external.csv
a36116c2deac07895b79ce97a2f99a1b3720ac4892995ff5c3b9ccb397ed2bc5  kaggle_download/parkinsons.data
b76b5a3bd3d5f568de97d3ff1fa621072f5ce187c10bbb3ffb54e98f2bd069df  external_dataset_2.csv
```
