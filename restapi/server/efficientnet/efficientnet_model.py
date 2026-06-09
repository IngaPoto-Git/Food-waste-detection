import onnxruntime as ort
import numpy as np
from PIL import Image
import cv2
import os


class EfficientNetModel:
    """
    EfficientNetB0 wrapper for food classification inference.
    Uses ONNX runtime for fast inference.
    """
    
    CLASS_NAMES = {
        0: "baked potatoes", 1: "board", 2: "bread", 3: "butter", 4: "cereals",
        5: "coffee cup", 6: "cucumber", 7: "cup", 8: "cutlet", 9: "fish",
        10: "fish hake", 11: "fork", 12: "french fries", 13: "fried cod", 14: "fried egg",
        15: "garbage", 16: "gelatin", 17: "grape", 18: "greens", 19: "grilled chop",
        20: "grilled steak", 21: "ham", 22: "knife", 23: "lasagna", 24: "lettuce",
        25: "lime", 26: "mashed potatoes", 27: "meatballs", 28: "melon", 29: "minced meat",
        30: "mushrooms", 31: "mussel", 32: "olives", 33: "omelet", 34: "onion",
        35: "pasta", 36: "pineapple", 37: "pizza", 38: "plate", 39: "pork",
        40: "pork belly", 41: "pork intestines", 42: "pork loin", 43: "rice", 44: "salmon",
        45: "scrambled eggs", 46: "scrambled eggs with bacon", 47: "soup", 48: "soupbowl",
        49: "spaghetti", 50: "spoon", 51: "steak", 52: "steaks with mushrooms",
        53: "stewed veal", 54: "strawberry", 55: "toasted bread", 56: "tomato",
        57: "tuna", 58: "tuna with mushrooms", 59: "tuna with pasta", 60: "turkey steak",
        61: "vegetables", 62: "water", 63: "water cup", 64: "watermelon",
        65: "beef", 66: "cake", 67: "carrot", 68: "cheese", 69: "chicken",
        70: "chips", 71: "chocolate", 72: "egg", 73: "ice cream", 74: "juice",
        75: "milk", 76: "orange", 77: "pancake", 78: "salad", 79: "sandwich",
        80: "sausage", 81: "shrimp", 82: "tea", 83: "waffle", 84: "yogurt", 85: "bowl"
    }
    
    def __init__(self, model_path: str = "server/efficientnet/weights/efficientnet_food_model.onnx"):
        self.model_path = model_path
        self.model = None
        self.input_shape = (224, 224)
        self.load_model()
    
    def load_model(self):
        try:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Model not found at {self.model_path}")
            providers = ['CPUExecutionProvider']
            self.model = ort.InferenceSession(self.model_path, providers=providers)
            print(f"✓ EfficientNet model loaded from {self.model_path}")
            return True
        except Exception as e:
            print(f"✗ Error loading EfficientNet model: {e}")
            return False
    
    def preprocess_image(self, image_crop: np.ndarray) -> np.ndarray:
        try:
            if isinstance(image_crop, Image.Image):
                image_array = np.array(image_crop)
            else:
                image_array = image_crop
            if len(image_array.shape) == 3 and image_array.shape[2] == 3:
                image_array = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
            image_resized = cv2.resize(image_array, self.input_shape)
            image_normalized = image_resized.astype(np.float32) / 255.0
            image_batch = np.expand_dims(image_normalized, axis=0)
            return image_batch
        except Exception as e:
            print(f"✗ Error preprocessing image: {e}")
            return None
    
    def predict(self, image_crop: np.ndarray) -> dict:
        try:
            if self.model is None:
                return {"error": "Model not loaded"}
            processed_image = self.preprocess_image(image_crop)
            if processed_image is None:
                return {"error": "Image preprocessing failed"}
            input_name = self.model.get_inputs()[0].name
            output_name = self.model.get_outputs()[0].name
            predictions = self.model.run([output_name], {input_name: processed_image})
            logits = predictions[0][0]
            top_k = 3
            top_indices = np.argsort(logits)[::-1][:top_k]
            exp_logits = np.exp(logits - np.max(logits))
            probabilities = exp_logits / np.sum(exp_logits)
            top_predictions = []
            for idx in top_indices:
                top_predictions.append({
                    "class_id": int(idx),
                    "class_name": self.CLASS_NAMES.get(int(idx), f"unknown_{idx}"),
                    "confidence": float(probabilities[idx])
                })
            return {
                "predicted_class_id": int(top_indices[0]),
                "predicted_class_name": self.CLASS_NAMES.get(int(top_indices[0]), f"unknown_{top_indices[0]}"),
                "confidence": float(probabilities[top_indices[0]]),
                "top_3_predictions": top_predictions,
                "success": True
            }
        except Exception as e:
            print(f"✗ Error during prediction: {e}")
            return {"error": str(e), "success": False}
    
    def batch_predict(self, image_crops: list) -> list:
        predictions = []
        for crop in image_crops:
            predictions.append(self.predict(crop))
        return predictions
