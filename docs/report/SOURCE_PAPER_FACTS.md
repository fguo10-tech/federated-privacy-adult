# Reported reference values

This file preserves reported reference values and their method summary without bibliographic
citations.

## Method

Clients in medical, financial and user-data domains each hold a local dataset and train a
shared model locally by gradient descent on their own loss. Only model parameters are sent to a
central server, which combines the client updates into a global model by averaging them, and
noise is added to the clients' gradient updates for differential privacy. Homomorphic
encryption and secure multi-party computation are named as further techniques for protecting
the updates. The method is compared with support vector machine, random forest and decision
tree baselines on accuracy, precision, recall and F1.

## Reported values

The values below are `[Paper-reported]`. They come from a different setup, are shown for
reference only and are not compared with values from this code.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| SVM | 0.3124 [Paper-reported] | 0.1032 [Paper-reported] | 0.2987 [Paper-reported] | 0.1543 [Paper-reported] |
| Random Forest | 0.3278 [Paper-reported] | 0.1147 [Paper-reported] | 0.3156 [Paper-reported] | 0.1679 [Paper-reported] |
| Decision Tree | 0.2945 [Paper-reported] | 0.0978 [Paper-reported] | 0.2764 [Paper-reported] | 0.1432 [Paper-reported] |
| The paper's method | 0.35 [Paper-reported] | 0.1255 [Paper-reported] | 0.35 [Paper-reported] | 0.1815 [Paper-reported] |
