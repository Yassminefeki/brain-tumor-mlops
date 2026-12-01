---
title: Brain Tumour MRI Classifier
emoji: 🧠
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.32.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: ResNet-18 brain tumour MRI classifier with Grad-CAM
models:
- yesm1f/brain-tumor-resnet18
---

# Brain tumour MRI classifier

Upload one T1-weighted contrast-enhanced brain MRI slice (`.mat` from the Figshare dataset,
`.png` or `.jpg`), or click one of the three examples. The demo returns the probabilities of
**meningioma, glioma and pituitary tumour**, and a **Grad-CAM** heat map showing which
regions drove the prediction.

- Model: ResNet-18 fine-tuned from ImageNet, run `resnet18-aug`: test accuracy 0.921, test
  macro-F1 0.916 (0.921 ± 0.017 over 5 patient-level folds), on 35 patients never seen in
  training. Versioned on the Hub:
  [yesm1f/brain-tumor-resnet18](https://huggingface.co/yesm1f/brain-tumor-resnet18).
- Code, training pipeline and results:
  [github.com/Yassminefeki/brain-tumor-mlops](https://github.com/Yassminefeki/brain-tumor-mlops).
  This Space is redeployed automatically after every successful CI run on `main`.

> **Educational project, not a medical device.** The predictions are not a medical
> diagnosis. Do not upload identifiable patient images.
