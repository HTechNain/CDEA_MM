CDEA: Consistency Distance & Error Attribution

A multimodal deep learning model for detecting clinically significant errors in radiology reports by cross-referencing report text against the corresponding chest X-ray image.

Overview

Radiology reports occasionally contain errors introduced during dictation, transcription, or template reuse — a wrong side mentioned, an understated or overstated severity, a fabricated finding, or a finding that was missed entirely. CDEA is trained to catch these by jointly reasoning over the image and the report text, flagging four error categories:


Laterality — left/right side mismatch (e.g. report says "left" but the finding is on the right)
Severity — mismatch between described and actual severity (e.g. "trace" effusion reported as "large")
Fabrication — a finding mentioned in the report that isn't supported by the image
Missing — a finding visible in the image that the report fails to mention


Architecture

Chest X-ray  ->  DenseNet-121 (ImageNet pretrained)  ->  512-d image features
Report text  ->  ClinicalBERT                        ->  512-d text features
                              |
                  Concatenation (1024-d)
                              |
              Linear(1024->256) -> ReLU -> Dropout
                              |
                  Linear(256->4)  ->  4 binary outputs
                  [laterality, severity, fabrication, missing]


Image encoder: DenseNet-121, pretrained on ImageNet
Text encoder: Bio_ClinicalBERT (emilyalsentzer/Bio_ClinicalBERT), frozen for the first 3 epochs then fine-tuned end-to-end
Fusion: late fusion via feature concatenation followed by a shared classification head
Output: 4 independent binary predictions via a multi-label sigmoid classifier


Dataset

Training data is synthetically generated from real MIMIC-CXR radiology reports paired with their structured CheXpert finding labels. Errors are injected into the original report text using a locally-hosted LLM, conditioned on the confirmed findings for that study, producing realistic but labeled error variants alongside the original (consistent) reports.

SplitSamplesTrain7,864Validation1,494Test1,985

Results

Evaluated on the held-out test set:

Error TypeF1PrecisionRecallAccuracyLaterality0.6580.6770.6410.796Severity0.8490.8230.8770.952Fabrication0.9590.9590.9590.994Missing0.9600.9620.9590.984Macro F10.857

An ablation study across four configurations (text-only, alternate image encoder, alternate text encoder, image-only) confirms that the clinical-domain text encoder is the most critical architectural component, while the image modality contributes a smaller but consistent improvement.

Setup

pip install torch torchvision transformers pandas scikit-learn tqdm nltk

Training

python app.py

Expects train.csv, val.csv, test.csv with columns:
image_id, text, consistent, laterality, severity, fabrication, missing

and a zip archive of chest X-ray images indexed by study ID.

Known limitations

Laterality detection currently has high recall but lower precision — the model occasionally flags consistent reports that mention "left" or "right" in a non-error context. This is attributed to insufficient hard-negative examples in the training data and is an active area of improvement.
