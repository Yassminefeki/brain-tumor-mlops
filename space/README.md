---
title: Brain Tumour MRI Classifier
emoji: 🧠
colorFrom: indigo
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: ResNet-18 brain tumour MRI classifier with Grad-CAM
models:
- yesm1f/brain-tumor-resnet18
---

# Brain tumour MRI classifier

Upload one T1-weighted contrast-enhanced brain MRI slice (`.mat` from the Figshare dataset,
`.png` or `.jpg`), or click one of the three examples. The page returns the probabilities of
**meningioma, glioma and pituitary tumour**, and a **Grad-CAM** heat map showing which
regions drove the prediction.

Everything runs **in your browser**: the model is an ONNX export run with ONNX Runtime Web,
and the preprocessing is a JavaScript copy of the training pipeline (tested to give the same
pixels as the Python code). The file you choose is never uploaded.

- Model: ResNet-18 fine-tuned from ImageNet, run `resnet18-aug`: test accuracy 0.921, test
  macro-F1 0.916 (0.921 ± 0.017 over 5 patient-level folds), on 35 patients never seen in
  training. Versioned on the Hub:
  [yesm1f/brain-tumor-resnet18](https://huggingface.co/yesm1f/brain-tumor-resnet18)
  (`config.json` names the repository and the revision served).
- Code, training pipeline and results:
  [github.com/Yassminefeki/brain-tumor-mlops](https://github.com/Yassminefeki/brain-tumor-mlops).
  This Space is redeployed automatically after every successful CI run on `main`.

> **Educational project, not a medical device.** The predictions are not a medical
> diagnosis. Do not upload identifiable patient images.
