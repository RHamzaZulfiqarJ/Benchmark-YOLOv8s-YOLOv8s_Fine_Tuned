AI 375 Computer Vision - Assignment 2
Small Object Detection Using YOLOv8: Baseline vs Fine-Tuned Model
=====================================================================

Name: Hamza Zulfiqar    Roll No: F2023376057
GitHub repository: https://github.com/RHamzaZulfiqarJ/Benchmark-YOLOv8s-YOLOv8s_Fine_Tuned


1. CONTENTS
-----------
baseline_yolov8s.ipynb      Baseline: pretrained yolov8s.pt (COCO) evaluated on
                            the VisDrone test-dev split without any training,
                            sample images and its real-time demo.
finetune_yolov8s.ipynb      Fine-tuning of yolov8s on VisDrone, evaluation on the
                            same test split, comparison with the baseline,
                            graphs, sample images and the real-time demo.
CV_Assignment2_Report.docx  Technical report.
Outputs/
  baseline/                 baseline_results.csv (all metrics and timings),
                            baseline_preds.pkl (test-set predictions),
                            baseline_samples.png, samples/ (ground truth and
                            baseline images), demo_output.mp4 (20 s demo)
  finetuned/                best.pt (fine-tuned model weights),
                            train_config.yaml (all training arguments),
                            finetuned_results.csv, finetuned_preds.pkl,
                            finetuned_test_10_classes.csv, comparison_table.csv,
                            comparison_graph.png, loss_curves.png,
                            confidence_comparison.png, sample_confidence.csv,
                            samples_gt_baseline_finetuned.png, samples/,
                            test_10_classes/ (PR curves, confusion matrix),
                            demo_output.mp4 (20 s demo)
  runs/yolov8s_visdrone/    Ultralytics training run: results.csv (per-epoch
                            losses and metrics), args.yaml and plots
  demo_input.mp4            Drone video used for both demos (not in the
                            repository): "Busy intersection aerial view" from
                            Mixkit, Mixkit Stock Video Free License, download
                            the 720p version from
                            https://mixkit.co/free-stock-video/busy-intersection-aerial-view-60/

best.pt is the only weight file in the repository (the epoch checkpoints
and last.pt are left out). yolov8s.pt is downloaded automatically by
Ultralytics.


2. DATASET
----------
VisDrone2019-DET, YOLO-format copy from Kaggle:
  https://www.kaggle.com/datasets/banuprasadb/visdrone-dataset
  (original: https://github.com/VisDrone/VisDrone-Dataset)

Classes (10): pedestrian, people, bicycle, car, van, truck, tricycle,
              awning-tricycle, bus, motor

Split                            Images   Labelled boxes   Used for
VisDrone2019-DET-train            6,471          343,205   training
VisDrone2019-DET-val                548           38,759   validation / best.pt
VisDrone2019-DET-test-dev         1,610           75,102   final test (both models)
VisDrone2019-DET-test-challenge   1,580        no labels   not used

The test split was never used for training or model selection.


3. PREPROCESSING
----------------
- Labels were already in YOLO format (class xc yc w h, normalised) and were
  used unchanged. The "ignored region" and "others" categories of the original
  VisDrone annotation are not part of this copy.
- The notebooks expect the dataset in this layout and write the dataset YAML
  file (Dataset/visdrone.yaml) themselves:
      Dataset/VisDrone_Dataset/VisDrone2019-DET-train/{images,labels}
      Dataset/VisDrone_Dataset/VisDrone2019-DET-val/{images,labels}
      Dataset/VisDrone_Dataset/VisDrone2019-DET-test-dev/{images,labels}
- Both models use an input size of 640 (letterbox resize of the longer side).
- Training augmentation: Ultralytics defaults (mosaic, random scale and
  translation, HSV jitter, horizontal flip); mosaic is turned off for the last
  10 epochs. Training images are cached in RAM.
- For the baseline vs fine-tuned comparison both models are scored on the six
  classes that COCO and VisDrone share:
      person  = pedestrian + people        bicycle = bicycle
      car     = car + van                  truck   = truck
      bus     = bus                        motor   = motor (COCO motorcycle)
  tricycle and awning-tricycle have no COCO class and are left out of the
  comparison. The fine-tuned model is also evaluated on all 10 classes.


4. TRAINING CONFIGURATION (fine-tuned model)
--------------------------------------------
Model / initial weights   YOLOv8s / yolov8s.pt (COCO pretrained)
Epochs                    50 (early stopping patience 20, not triggered)
Batch size                16
Image size                640
Optimizer                 SGD, momentum 0.937, weight decay 0.0005
Learning rate             lr0 0.01, linear decay to 0.0001 (lrf 0.01),
                          3 warm-up epochs
Mixed precision           AMP on
Best model selection      highest validation mAP@0.5:0.95 (best.pt)
Full argument list        Outputs/finetuned/train_config.yaml

Training was done on Google Colab (Tesla T4) and took two sessions: after the
first 10 epochs the session ended and training was continued from last.pt
with Ultralytics' resume=True, so the run in Outputs/runs/ is one 50-epoch
run. The notebook only contains the plain model.train() call; that cell has
no output because training was not run again locally, and the training
history is shown by the next cell (loss curves from results.csv).


5. EXECUTION ENVIRONMENT
------------------------
Training: Google Colab, NVIDIA Tesla T4 (16 GB), ultralytics 8.4.225.
Evaluation, timing and demos: local conda environment, Python 3.12,
torch 2.14.1 + CUDA 13.0, ultralytics 8.4.225, NVIDIA RTX A2000 8 GB laptop
GPU. Both models were evaluated and timed on the same GPU.


6. REQUIRED LIBRARIES
---------------------
ultralytics==8.4.225 (pip install ultralytics==8.4.225), which also installs
torch, torchvision, numpy, pandas, matplotlib, opencv-python and pyyaml.
Use a CUDA build of torch for GPU training and timing.


7. RANDOM SEED
--------------
seed=0 with deterministic=True for Ultralytics training. Evaluation has no
random parts. Results can still differ slightly between runs because of
non-deterministic GPU operations.


8. HOW TO REPRODUCE
-------------------
1. Download the dataset from Kaggle and put it in Dataset/VisDrone_Dataset/
   (layout as in section 3). Download the Mixkit clip from the link in
   section 1 and save it as Outputs/demo_input.mp4.
2. Open baseline_yolov8s.ipynb from the project folder and run all cells. It
   evaluates the pretrained model, saves its results to Outputs/baseline/ and
   records the baseline demo.
3. Open finetune_yolov8s.ipynb and run all cells. It writes the dataset YAML,
   trains the model (about 1.5 hours on a T4), evaluates it on the same test
   images, compares it with the baseline results from step 2, makes the
   graphs and sample images and records the fine-tuned demo. To use the
   provided best.pt instead of training again, copy Outputs/finetuned/best.pt
   to Outputs/runs/yolov8s_visdrone/weights/best.pt and skip the training
   cell.
On Colab, run !pip install ultralytics==8.4.225 first and change the paths
at the top of the notebooks to the Drive folder.

Both demo cells play the same 20 s of the video (from second 21) in a live
window with boxes, labels, confidence scores and FPS, using confidence 0.3.
The baseline only shows the six COCO classes that also exist in VisDrone.
Use 0 instead of the file name in cv2.VideoCapture to use a webcam.


9. MAIN RESULTS (test-dev, six shared classes, 73,973 objects, RTX A2000)
--------------------------------------------------------------------------
Metric                 Baseline   Fine-tuned
Precision                 0.290        0.560
Recall                    0.117        0.377
mAP@0.5                   0.095        0.370
mAP@0.5:0.95              0.054        0.216
mAP@0.5 small objects     0.032        0.179
Inference time (ms)        6.01         6.17
FPS                       121.7        116.7

Fine-tuned model on all 10 classes (model.val): precision 0.444,
recall 0.345, mAP@0.5 0.314, mAP@0.5:0.95 0.179.
