# Chest X-ray Image Classification | DenseNet121

**[Open the interactive dashboard](https://ndautukwabala-lab.github.io/africa-infrastructure-intelligence/projects/xray-classification/)** · A live browser demo.

An educational transfer-learning project using the public [Kaggle Chest X-Ray Images dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia). It classifies dataset labels, not patients. **Not clinically validated and not for diagnosis, triage or treatment decisions.**

[Open the notebook](CNN_Pnuemonia.ipynb) · [Confusion matrix](confusion_matrix.png) · [Training accuracy](train_accuracy.png) · [Training loss](train_loss.png)

## What the recorded run shows

| Held-out dataset metric | Recorded notebook result |
|---|---:|
| Accuracy | 73.56% |
| ROC AUC (Keras AUC) | 0.755 |
| Precision | 70.34% |
| Recall | 99.74% |

These are the recorded results from one notebook run on the dataset's test split, not a new independent reproduction. The high recall is reported with the lower precision and the confusion matrix; recall by itself is not a deployment claim.

## Reproduce the workflow

Open the notebook in Google Colab with a GPU runtime. The first cell uses KaggleHub to download the data; use the dataset under its publisher's terms. Run the train, validation and test workflow in order. It resizes images to 224×224, uses augmentation for training, fits an ImageNet-initialized DenseNet121, fine-tunes its final layers, and evaluates on the provided test split. Results may differ across environments or runs.

## Before treating this as a robust benchmark

- Verify patient-level independence across splits where identifiers permit.
- Compare against a simple baseline, report class counts and uncertainty, and choose thresholds on validation data, not the test set.
- Seek external validation and evaluate calibration and performance across sources. None of these checks is established by the recorded run alone.
