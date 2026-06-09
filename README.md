# Food Waste Detection on Canteen Plates using Deep Learning

**Author:** Inga Poto | Student Number: 3936071 | University of the Western Cape

## Overview

This project extends the food waste detection platform developed by Ferreira et al. (2025), which used YOLOv11 for plate-level food waste detection in canteen environments. This extension proposes and implements a YOLOv11 + EfficientNet ensemble model to improve classification accuracy, addressing the limitation of low confidence scores observed in the baseline system.

## Original Work

- **Paper:** Food Waste Detection in Canteen Plates Using YOLOv11
- **Authors:** João Ferreira, Paulino Cerqueira, Jorge Ribeiro
- **Published:** Applied Sciences, 15(13), 7137, 2025
- **Link:** https://www.mdpi.com/2076-3417/15/13/7137

## My Contribution

- Integrated EfficientNetB0 as a secondary classification model alongside YOLOv11
- Trained EfficientNet on the expanded 85-category COCO dataset (862 images)
- Exported EfficientNet to ONNX format for CPU-compatible deployment
- Modified the FastAPI backend to route detected regions through the ensemble pipeline
- Containerised the full ensemble system using Docker

## How to Run

```bash
docker compose up --build -d
```

Then open: http://localhost:4173

## Dataset

https://universe.roboflow.com/project-eyfif/proj3-food-waste-detection
