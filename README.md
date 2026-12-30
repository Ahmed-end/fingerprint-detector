# Fingerprint Alteration Detector

Classifies a fingerprint as real, obliteration, central rotation or z-cut
(ResNet18, fine-tuned on SOCOFing). Train, validation and test use different people.

## Run

    pip install -r requirements.txt
    python train.py --data archive/SOCOFing
    python app.py

Training uses CUDA automatically when supported, and falls back to CPU for GPUs with
an unsupported compute capability. You can explicitly select a device:

    python train.py --data archive/SOCOFing --device cpu

## Results
See `results.txt` (created by training).

## Limitations
- Alterations in SOCOFing are computer-generated; real physical tampering was not tested.
- Images from other fingerprint scanners were not tested.
- The model always picks one of four classes, even for unrelated images.

## Dataset
SOCOFing (Sokoto Coventry Fingerprint Dataset), Shehu et al. Not included in this repo.

queued_call()
epoch 1: val macro F1 0.9839
epoch 2: val macro F1 0.9905
epoch 3: val macro F1 0.9874
epoch 4: val macro F1 0.9856
epoch 5: val macro F1 0.9856
                  precision    recall  f1-score   support

            Real     0.9771    0.9967    0.9868       900
    Obliteration     1.0000    0.9989    0.9994      2683
Central rotation     0.9988    0.9951    0.9970      2473
           Z-cut     0.9969    0.9943    0.9956      2262

        accuracy                         0.9963      8318
       macro avg     0.9932    0.9962    0.9947      8318
    weighted avg     0.9963    0.9963    0.9963      8318

Confusion matrix (rows = truth, columns = prediction):
[[ 897    0    1    2]
 [   2 2680    1    0]
 [   7    0 2461    5]
 [  12    0    1 2249]]

Accuracy by difficulty level:
  Easy: 0.9904 (2697 images)
  Hard: 1.0000 (2156 images)
  Medium: 0.9992 (2565 images)
  Real: 0.9967 (900 images)