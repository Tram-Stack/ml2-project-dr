# T-27 — preprocessing and morphology features (report draft)

## Preprocessing

All APTOS fundus images follow the shared preprocessing procedure. Images are decoded as RGB, dark borders are removed using a grayscale threshold of 7, and contrast is enhanced with CLAHE on the lightness channel in Lab color space (clip limit 2.0, grid 8 x 8). The result is resized to 600 x 600 pixels using bilinear interpolation. The same deterministic procedure is used for the frozen CNN features and the morphology extension. The grouped split comprises 2,565 training images, 549 validation images and 548 held-out images.

## Proposed morphological feature extraction (T-13)

In the extension, the green channel is smoothed with a 3 x 3 Gaussian kernel. A largest-connected-component mask of non-dark pixels defines an approximate retinal field. Morphological closing fills small gaps, and erosion removes a narrow margin to reduce border artifacts. A bank of oriented linear black-hat operators highlights dark, elongated structures. An Otsu threshold restricted to the retinal field and connected-component area filtering produce a vessel-like mask.

Dark candidate regions are derived from an elliptical black-hat response outside a slightly dilated vessel mask. Bright candidate regions are derived from a top-hat response within the retinal field. Region size filters remove tiny components and unusually large responses. These regions are texture/contrast candidates, so shadows, normal anatomical structures and imaging artifacts may also produce responses. The method has no pixel-level lesion supervision. Visual inspection uses training images only. The first displays show elongated vessel responses following visible vessel branches, but the bright mask also activates on normal structures and the dark mask sometimes responds to uneven illumination. These observations limit the interpretation to morphology features.

The feature vector B contains 11 values. Vessel density and skeleton density are normalized by the approximate retinal-field area; the number of vessel-like connected components provides the third vessel descriptor. For each dark and bright candidate mask, connected-component count, total area fraction, mean component area and largest component area are recorded. Rows follow the fixed split order and are accompanied by image IDs and column names.

## Reproduction and evaluation

The extension fits feature scaling and each regression model exclusively on training data. The five candidate models are Ridge, SVR, Random Forest, KNN and Decision Tree. Validation RMSE selects the configuration, after which the common validation-only Nelder–Mead threshold procedure maps continuous scores to grades. Held-out predictions can be exported to private storage for group review; evaluation remains sealed until the gate. The extension is distinct from the agreed primary comparison of SVM, RF and fine-tuned B7.

The Kaggle extraction completed for all 3,662 images, yielding a 3,662 x 11 feature matrix and 12 training-only overlay files. The overlays illustrate both vessel tracking and false candidate responses. Pixel-level segmentation accuracy cannot be measured without reference masks. The validation grid is a supplementary experiment; the agreed SVM/RF/B7 comparison remains the primary protocol.

## Supplementary validation results

The validation results below use 549 observations; the selected model configuration minimizes validation RMSE. The common D results for SVR and RF are carried over from the primary experiment. The remaining 18 combinations were run on Kaggle using APTOS and the Version 6 features.

| Feature set | Ridge QWK | SVR QWK | RF QWK | KNN QWK | DT QWK |
|---|---:|---:|---:|---:|---:|
| A (handcrafted) | 0.7621 | 0.7906 | 0.7629 | 0.7105 | 0.6772 |
| B (morphology) | 0.7685 | 0.7768 | 0.7576 | 0.7147 | 0.7180 |
| A+B | 0.8086 | 0.8073 | 0.8365 | 0.7808 | 0.7215 |
| D (frozen EyePACS CNN) | 0.9041 | 0.8986 | 0.9135 | 0.8999 | 0.8784 |

The combination A+B improved QWK over either feature set alone for all five regressors. RF on A+B gave QWK 0.8365 and RMSE 0.7078, compared with QWK 0.7629 on A and 0.7576 on B. This indicates complementary information in the candidate masks. Frozen CNN features D performed better across all five models in this validation split; D RF reached QWK 0.9135 and RMSE 0.5329. The additional comparisons are exploratory because both parameter and threshold selection used the validation set. ImageNet features C and metadata M were unavailable, so 20 of the 30 original feature/model combinations have validation results. No test metric was computed.

The private Kaggle notebook contains the training overlays, all supplemental grids, validation summaries, thresholds and predictions.
