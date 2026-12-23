# Goldfish

This aquaculture capstone covers fish detection, size estimation, monitoring, and automated feeding. This repository contains datasets, training materials, and test scripts.

## Project repositories

| Repository | Role |
| --- | --- |
| [Goldfish AI](https://github.com/geestg/goldfish-ai) | Companion application for the Goldfish AI project |
| [Goldfish Web](https://github.com/geestg/goldfish-web) | Web monitoring dashboard |
| [Goldfish CV & IoT](https://github.com/geestg/goldfish_cv_iot) | Computer vision and IoT integration |
| [Goldfish Feeder System](https://github.com/geestg/goldfish_feeder_system) | Feeder system implementation |
| [Goldfish Size and Count Detection Using YOLOv8](https://github.com/geestg/Goldfish-Size-and-Count-Detection-Using-YOLOv8) | Fish size estimation and counting model |

## Related prototypes

- [eFishery CV](https://github.com/geestg/eFishery-cv) — computer vision and IoT prototype.
- [eFeeder Web](https://github.com/geestg/IoT-based-Automatic-Feeder-eFeeder-) — web application for an IoT-based automatic feeder.
- [PA EFeeder](https://github.com/geestg/PA_Efeeder) — related eFeeder project.
- [Automatic Fish Feeding with IoT and Computer Vision](https://github.com/geestg/Sistem-Pemberian-Pakan-Ikan-Otomatis-Menggunakan-Sistem-IoT-dan-Computer-Vision) — related automatic feeding project.


## Dataset and scripts

| Path | Purpose |
| --- | --- |
| [`dataset/`](dataset/) | Dataset files used by this project |
| [`videos/`](videos/) | Video assets |
| [`frame.py`](frame.py) | Extracts video frames with OpenCV |
| [`rename.py`](rename.py) | Renames images in place |
| [`test_pose.py`](test_pose.py) | Runs pose inference with an Ultralytics model |

The scripts use local Windows paths. Set the input, output, and weight paths as applicable before running them. Use a copy of your images when running `rename.py`.
