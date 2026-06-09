import onnxruntime as ort
import numpy as np
from PIL import Image

CLASS_NAMES = ["asparagus", "baked potatoes", "cabbage rice", "cabidela rice", "carrot", 
               "chicken", "chicken steak", "chips", "cutlet", "fish hake", "fork", 
               "french fries", "fried egg", "garbage", "grilled chop", "knife", "lasagna", 
               "lettuce", "olives", "pasta", "plate", "pork", "pork intestines", 
               "pork involtini", "rice", "scrambled eggs with bacon", "spoon", 
               "steaks with mushroom", "steaks with mushrooms", "steamed veal", 
               "stewed veal", "toasted bread"]

class EfficientNetModel:
    def __init__(self):
        self.session = self.load_model()

    def load_model(self):
        try:
            print("Loading EfficientNet ONNX model...")
            session = ort.InferenceSession("server/efficientnet_food_model.onnx")
            return session
        except Exception as e:
            print(f"Error loading EfficientNet: {e}")
            return None

    def classify(self, image, box):
        try:
            if self.session is None:
                return None, None
            flat_box = [item for sublist in box for item in (sublist if isinstance(sublist, list) else [sublist])]
            x1, y1, x2, y2 = map(int, flat_box[:4])
            crop = image.crop((x1, y1, x2, y2))
            crop = crop.resize((224, 224))
            img_array = np.array(crop).astype(np.float32) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            input_name = self.session.get_inputs()[0].name
            predictions = self.session.run(None, {input_name: img_array})[0]
            class_id = np.argmax(predictions[0])
            confidence = predictions[0][class_id]
            return CLASS_NAMES[class_id], float(confidence)
        except Exception as e:
            print(f"EfficientNet classification error: {e}")
            return None, None
