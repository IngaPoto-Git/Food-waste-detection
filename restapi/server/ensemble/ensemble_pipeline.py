import numpy as np
import cv2
from PIL import Image
from typing import Tuple, List, Dict
from server.yolo.yolo import YOLOModel
from server.efficientnet.efficientnet_model import EfficientNetModel


class EnsemblePipeline:
    YOLO_CONFIDENCE_THRESHOLD = 0.70
    YOLO_WEIGHT = 0.65
    EFFICIENTNET_WEIGHT = 0.35
    MIN_CONFIDENCE_THRESHOLD = 0.50

    def __init__(self):
        self.yolo_model = YOLOModel()
        self.efficientnet_model = EfficientNetModel()
        self.ensemble_stats = {
            "total_detections": 0,
            "yolo_only": 0,
            "efficientnet_refined": 0,
            "ensemble_merged": 0
        }

    def extract_crop_from_detection(self, image: np.ndarray, box: list, margin: float = 0.1) -> np.ndarray:
        try:
            if isinstance(image, Image.Image):
                image_array = np.array(image)
            else:
                image_array = image
            height, width = image_array.shape[:2]
            if isinstance(box[0], (list, tuple)):
                box = box[0]
            x1, y1, x2, y2 = box
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            box_width = x2 - x1
            box_height = y2 - y1
            margin_x = int(box_width * margin)
            margin_y = int(box_height * margin)
            x1 = max(0, x1 - margin_x)
            y1 = max(0, y1 - margin_y)
            x2 = min(width, x2 + margin_x)
            y2 = min(height, y2 + margin_y)
            crop = image_array[y1:y2, x1:x2]
            return crop
        except Exception as e:
            print(f"✗ Error extracting crop: {e}")
            return None

    def merge_predictions(self, yolo_pred: Dict, efficientnet_pred: Dict) -> Dict:
        try:
            yolo_confidence = yolo_pred.get("confidence", 0)
            efficientnet_confidence = efficientnet_pred.get("confidence", 0)
            ensemble_confidence = (
                yolo_confidence * self.YOLO_WEIGHT +
                efficientnet_confidence * self.EFFICIENTNET_WEIGHT
            )
            yolo_higher = yolo_confidence >= efficientnet_confidence
            return {
                "yolo_confidence": yolo_confidence,
                "efficientnet_confidence": efficientnet_confidence,
                "ensemble_confidence": ensemble_confidence,
                "primary_source": "yolo" if yolo_higher else "efficientnet",
                "yolo_prediction": yolo_pred.get("label_name", "unknown"),
                "efficientnet_prediction": efficientnet_pred.get("predicted_class_name", "unknown"),
                "final_prediction": yolo_pred.get("label_name") if yolo_higher else efficientnet_pred.get("predicted_class_name")
            }
        except Exception as e:
            print(f"✗ Error merging predictions: {e}")
            return {}

    def predict(self, image: Image.Image) -> Tuple[List[Dict], object, Dict]:
        self.ensemble_stats = {
            "total_detections": 0,
            "yolo_only": 0,
            "efficientnet_refined": 0,
            "ensemble_merged": 0
        }
        print("🔍 Running YOLO detection...")
        detected_objects_yolo, yolo_results = self.yolo_model.predict(image)
        if detected_objects_yolo is None:
            return None, None, self.ensemble_stats
        image_array = np.array(image)
        self.ensemble_stats["total_detections"] = len(detected_objects_yolo)
        print(f"📊 Refining {len(detected_objects_yolo)} detections with EfficientNet...")
        enhanced_objects = []
        for obj in detected_objects_yolo:
            yolo_confidence = obj.get("confidence", 0)
            if yolo_confidence > self.YOLO_CONFIDENCE_THRESHOLD:
                obj["ensemble_info"] = {
                    "method": "yolo_only",
                    "confidence": yolo_confidence
                }
                enhanced_objects.append(obj)
                self.ensemble_stats["yolo_only"] += 1
                print(f"  ✓ High YOLO confidence ({yolo_confidence:.2f}): {obj['label_name']}")
            else:
                try:
                    crop = self.extract_crop_from_detection(image_array, obj["box"], margin=0.1)
                    if crop is not None and crop.size > 0:
                        efficientnet_pred = self.efficientnet_model.predict(crop)
                        if efficientnet_pred.get("success", False):
                            merged = self.merge_predictions(obj, efficientnet_pred)
                            obj["ensemble_info"] = {
                                "method": "ensemble_merged",
                                "yolo_confidence": merged["yolo_confidence"],
                                "efficientnet_confidence": merged["efficientnet_confidence"],
                                "ensemble_confidence": merged["ensemble_confidence"],
                                "primary_source": merged["primary_source"],
                                "yolo_prediction": merged["yolo_prediction"],
                                "efficientnet_prediction": merged["efficientnet_prediction"],
                                "efficientnet_top_3": efficientnet_pred.get("top_3_predictions", [])
                            }
                            if merged["ensemble_confidence"] > self.MIN_CONFIDENCE_THRESHOLD:
                                obj["confidence"] = merged["ensemble_confidence"]
                                obj["label_name"] = merged["final_prediction"]
                            enhanced_objects.append(obj)
                            self.ensemble_stats["ensemble_merged"] += 1
                            print(f"  🔄 Ensemble refined: {merged['final_prediction']} (confidence: {merged['ensemble_confidence']:.2f})")
                        else:
                            obj["ensemble_info"] = {"method": "yolo_only", "confidence": yolo_confidence}
                            enhanced_objects.append(obj)
                            self.ensemble_stats["yolo_only"] += 1
                    else:
                        obj["ensemble_info"] = {"method": "yolo_only", "confidence": yolo_confidence}
                        enhanced_objects.append(obj)
                        self.ensemble_stats["yolo_only"] += 1
                except Exception as e:
                    print(f"  ⚠ Error refining detection: {e}")
                    obj["ensemble_info"] = {"method": "yolo_only", "confidence": yolo_confidence}
                    enhanced_objects.append(obj)
                    self.ensemble_stats["yolo_only"] += 1
        print(f"\n✅ Ensemble pipeline complete!")
        print(f"   Total: {self.ensemble_stats['total_detections']}")
        print(f"   YOLO only: {self.ensemble_stats['yolo_only']}")
        print(f"   Ensemble refined: {self.ensemble_stats['ensemble_merged']}")
        return enhanced_objects, yolo_results, self.ensemble_stats
