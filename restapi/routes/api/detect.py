from fastapi import APIRouter, File, UploadFile
from fastapi.responses import JSONResponse
from server.ensemble.ensemble_pipeline import EnsemblePipeline
from PIL import Image
import io
import base64

router = APIRouter()
ensemble_pipeline = EnsemblePipeline()


@router.post("/detect")
async def detect_objects(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes))

        detected_objects, results, ensemble_stats = ensemble_pipeline.predict(image)

        if results is None:
            return JSONResponse(
                content={"error": "Error in object detection"}, status_code=500
            )

        output_image_path = "output_image.jpg"
        results[0].save(output_image_path)

        clustering_image_path = "clustering_image.jpg"
        clustering_image = generate_clustering_image(results[0])
        clustering_image.save(clustering_image_path)

        with open(output_image_path, "rb") as image_file:
            base64_image = base64.b64encode(image_file.read()).decode("utf-8")

        with open(clustering_image_path, "rb") as image_file:
            base64_clustering_image = base64.b64encode(image_file.read()).decode("utf-8")

        garbage_classes = {15.0}
        ignore_classes = {11.0, 22.0, 50.0, 7.0, 63.0, 48.0, 38.0, 1.0}

        plate_area = 0
        garbage_area = 0
        food_area = 0

        for obj in detected_objects:
            obj_label = obj["label"]
            obj_area = obj["area"]
            if obj_label == 38.0:
                plate_area += obj_area
            elif obj_label in garbage_classes:
                garbage_area += obj_area
            elif obj_label not in garbage_classes and obj_label not in ignore_classes:
                food_area += obj_area

        if plate_area == 0:
            plate_area = food_area + garbage_area

        if plate_area == 0:
            return JSONResponse(
                content={"error": "No food detected in the image"}, status_code=400
            )

        if plate_area > garbage_area:
            waste_percentage = (food_area / (plate_area - garbage_area)) * 100
        else:
            waste_percentage = 0

        waste_percentage = min(max(waste_percentage, 0), 100)

        return JSONResponse(
            content={
                "objects": detected_objects,
                "image_base64": base64_image,
                "clustering_image_base64": base64_clustering_image,
                "waste_percentage": waste_percentage,
                "food_area": food_area,
                "garbage_area": garbage_area,
                "plate_area": plate_area,
                "ensemble_stats": {
                    "total_detections": ensemble_stats["total_detections"],
                    "yolo_only": ensemble_stats["yolo_only"],
                    "ensemble_refined": ensemble_stats["ensemble_merged"],
                    "refinement_rate": f"{(ensemble_stats['ensemble_merged'] / max(1, ensemble_stats['total_detections']) * 100):.1f}%"
                }
            }
        )
    except Exception as e:
        return JSONResponse(
            content={"error": f"Unexpected error: {str(e)}"}, status_code=500
        )


def generate_clustering_image(result):
    from PIL import Image
    clustering_image_array = result.plot(boxes=False, labels=True, color_mode="class")
    clustering_image = Image.fromarray(clustering_image_array)
    return clustering_image
