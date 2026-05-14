# Deep Learning Model Comparison Projects

This repository contains two course-style deep learning projects:

- CIFAR-10 image classification with a custom CNN + MLP hybrid, a fine-tuned ResNet18, and a Vision Transformer.
- English-to-Urdu machine translation with a Transformer and an LSTM encoder-decoder baseline.

The notebooks contain the full experimentation workflow, while the Flask apps provide simple demos for inference. Trained checkpoints are intentionally excluded from version control.

## Project Files

- `cifar10_image_classification_comparison.ipynb`: CIFAR-10 training, evaluation, and model comparison notebook.
- `english_urdu_translation_comparison.ipynb`: English-Urdu translation training, tuning, and evaluation notebook.
- `cifar10_classifier_app.py`: Flask app for comparing CIFAR-10 model predictions on uploaded images.
- `english_urdu_translation_app.py`: Flask app for English-to-Urdu translation with Transformer and LSTM inference.
- `templates/cifar10_classifier.html`: upload UI used by the CIFAR-10 Flask app.
- `report_cifar10_image_classification.pdf`: image classification report.
- `report_english_urdu_translation.pdf`: machine translation report.
- `report_assets/`: exported charts, tables, and translation evaluation artifacts.
- `umc005-corpus/`: bilingual corpus used for the translation task.

## Setup

Use Python 3.10+ and install the main dependencies:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install flask pillow numpy pandas matplotlib seaborn scipy scikit-learn tqdm sentencepiece psutil
```

## Running The Apps

```bash
python cifar10_classifier_app.py
python english_urdu_translation_app.py
```

The demo apps expect the following local files to exist in the repository root:

- `cifar10_cnn_mlp_hybrid_state_dict.pth`
- `cifar10_cnn_mlp_hybrid_full_model.pth`
- `cifar10_resnet18_state_dict.pth`
- `cifar10_resnet18_full_model.pth`
- `cifar10_vit_state_dict.pth`
- `cifar10_vit_full_model.pth`
- `english_urdu_transformer_best.pt`
- `english_urdu_lstm_best.pt`

The translation app will regenerate the SentencePiece tokenizer files from `umc005-corpus/` if they are missing.

Checkpoint files are ignored by git and should not be pushed to GitHub. Generated tokenizer artifacts are also kept local.

## Results

### CIFAR-10 Image Classification

| Model | Accuracy | Precision | Recall | F1 Score | Training Time (s) | Peak Memory (MB) | Inference Time (ms/image) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN + MLP Hybrid | 0.8287 | 0.8298 | 0.8287 | 0.8255 | 363.64 | 201.78 | 0.0461 |
| Pretrained ResNet18 | 0.8193 | 0.8211 | 0.8193 | 0.8190 | 1293.12 | 1823.30 | 0.7785 |
| Vision Transformer | 0.7245 | 0.7308 | 0.7245 | 0.7233 | 415.98 | 142.08 | 0.1168 |

Best CIFAR-10 model: `CNN + MLP Hybrid` with `82.87%` test accuracy.

### English-Urdu Machine Translation

| Model | BLEU-4 | BLEU (1-4) | ROUGE-F1 | Test Loss | Perplexity | Training Time (s) | Peak Inference Memory (MB) | Latency (ms/sample) | Throughput (samples/s) | Parameters | Model Size (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformer | 0.0184 | 0.0800 | 0.4200 | 3.9047 | 49.6363 | 871.7874 | 2.0635 | 483.7858 | 2.0657 | 7,571,712 | 28.8838 |
| LSTM | 0.0024 | 0.0211 | 0.2946 | 4.9114 | 135.8339 | 581.1916 | 30.8271 | 61.5039 | 16.1776 | 11,456,416 | 43.7028 |

The Transformer produced the strongest translation quality, while the LSTM baseline trained faster and decoded more samples per second.

## Notes

- `report_assets/comparison_table_report.csv` contains the translation comparison table used above.
- `report_assets/transformer_tuning_results.csv` stores the Transformer hyperparameter search summary.
- The CIFAR-10 notebook saves figures and checkpoints locally, but those checkpoints are excluded from git.
