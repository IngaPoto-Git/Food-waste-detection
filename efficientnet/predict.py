import cv2
import requests
import numpy as np
from PIL import Image
import onnxruntime as ort
import sys

# ── Configuration ──────────────────────────────────────────
MODEL_PATH = "efficientnet_food_model.onnx"
YOLO_API   = "http://localhost:8000/api/detect"
IMG_SIZE   = 224

# Food class names (86 classes)
CLASS_NAMES = [
    'baked potatoes', 'board', 'bread', 'butter', 'cereals',
    'coffee cup', 'cucumber', 'cup', 'cutlet', 'fish',
    'fish hake', 'fork', 'french fries', 'fried cod', 'fried egg',
    'garbage', 'gelatin', 'grape', 'greens', 'grilled chop',
    'grilled steak', 'ham', 'knife', 'lasagna', 'lettuce',
    'lime', 'mashed potatoes', 'meatballs', 'melon', 'minced meat',
    'mushrooms', 'mussel', 'olives', 'omelet', 'onion',
    'pasta', 'pineapple', 'pizza', 'plate', 'pork',
    'pork belly', 'pork intestines', 'pork loin', 'rice', 'salmon',
    'scrambled eggs', 'scrambled eggs with bacon', 'soup', 'soupbowl', 'spaghetti',
    'spoon', 'steak', 'steaks with mushrooms', 'stewed veal', 'strawberry',
    'toasted bread', 'tomato', 'tuna', 'tuna with mushrooms', 'tuna with pasta',
    'turkey steak', 'vegetables', 'water', 'water cup', 'watermelon',
    'beef', 'cake', 'carrot', 'cheese', 'chicken',
    'chips', 'chocolate', 'egg', 'ice cream', 'juice',
    'milk', 'orange', 'pancake', 'salad', 'sandwich',
    'sausage', 'shrimp', 'tea', 'waffle', 'yogurt'
]

# ── Load ONNX model ─────────────────────────────────────────
print("Loading EfficientNet ONNX model...")
session = ort.InferenceSession(MODEL_PATH)
input_name = session.get_inputs()[0].name
print("Model loaded!")

# ── Ensemble function ───────────────────────────────────────
def detect_and_classify(image_path):
    print(f"\nProcessing: {image_path}")
    print("=" * 50)

    # Step 1: Send image to YOLOv11
    with open(image_path, 'rb') as f:
        response = requests.post(YOLO_API, files={"file": f})

    data = response.json()
    detections = data.get('objects', [])
    
    print(f"YOLOv11 detected {len(detections)} objects")
    print(f"Waste percentage: {data.get('waste_percentage', 0):.2f}%")
    print(f"Food area:        {data.get('food_area', 0)} px")
    print(f"Garbage area:     {data.get('garbage_area', 0)} px")

    if not detections:
        print("No objects detected!")
        return

    # Step 2: Load image with OpenCV for drawing
    img_pil = Image.open(image_path).convert("RGB")
    img_cv  = cv2.imread(image_path)

    # Step 3: Classify each detection with EfficientNet
    print("\n--- EfficientNet Classification ---")
    results = []
    for i, det in enumerate(detections):
        box = det.get('box', [[0, 0, img_pil.width, img_pil.height]])[0]
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])

        # Crop and classify
        crop = img_pil.crop((x1, y1, x2, y2)).resize((IMG_SIZE, IMG_SIZE))
        crop_array = np.array(crop, dtype=np.float32) / 255.0
        crop_array = np.expand_dims(crop_array, axis=0)

        pred = session.run(None, {input_name: crop_array})[0]
        class_idx = np.argmax(pred)
        confidence = float(np.max(pred)) * 100

        yolo_class = det.get('label_name', 'unknown')
        eff_class  = CLASS_NAMES[class_idx]

        result = {
            'detection': i + 1,
            'yolo_class': yolo_class,
            'yolo_confidence': round(det.get('confidence', 0) * 100, 2),
            'efficientnet_class': eff_class,
            'efficientnet_confidence': round(confidence, 2)
        }
        results.append(result)

        print(f"\nObject {i+1}: {yolo_class} ({result['yolo_confidence']}%)")
        print(f"  EfficientNet: {eff_class} ({confidence:.1f}%)")

        # Draw bounding box and label on image
        color = (0, 255, 0) if yolo_class != 'garbage' else (0, 0, 255)
        cv2.rectangle(img_cv, (x1, y1), (x2, y2), color, 2)
        label = f"YOLO:{yolo_class} | EFF:{eff_class}"
        cv2.putText(img_cv, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Save output image
    output_path = "output_detected.jpg"
    cv2.imwrite(output_path, img_cv)
    print(f"\nOutput image saved as: {output_path}")
    print("=" * 50)
    print("ENSEMBLE COMPLETE")
    return results

# ── Main ────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 predict.py <image_path>")
        print("Example: python3 predict.py plate.jpg")
    else:
        detect_and_classify(sys.argv[1])
