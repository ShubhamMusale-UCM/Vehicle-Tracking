# from ultralytics import YOLO

# model = YOLO(r"E:\Python\vehicle tracking new\best.pt")
# for i in range(1, 179):  # Assuming 178 images numbered from 1 to 178
#     model.predict(
#         source=f"{i}.jpg",
#         dest="results/result"+str(i),
#         conf=0.25,
#         save=True,
#         show=True
#     )













from ultralytics import YOLO
import os
import shutil

model = YOLO(r"E:\Python\vehicle tracking new\best.pt")
source_folder = "testing"
results_folder = "results"
os.makedirs(results_folder, exist_ok=True)

# Get all image files in the testing folder, sorted for consistent naming
image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp")
images = [f for f in os.listdir(source_folder) if f.lower().endswith(image_extensions)]
images.sort()

for idx, filename in enumerate(images, start=1):
    image_path = os.path.join(source_folder, filename)
    result = model.predict(
        source=image_path,
        conf=0.25,
        save=True,
        show=False  # Set to True if you want to display
    )
    # The result image is saved in 'runs/detect/predict' by default
    pred_folder = "results"
    # Find the most recent jpg file in the predict folder
    pred_images = [f for f in os.listdir(pred_folder) if f.lower().endswith(".jpg")]
    if not pred_images:
        print(f"No prediction image found for {filename}")
        continue
    # Get the latest file (by modification time)
    pred_images.sort(key=lambda x: os.path.getmtime(os.path.join(pred_folder, x)), reverse=True)
    pred_image = os.path.join(pred_folder, pred_images[0])
    dest_image = os.path.join(results_folder, f"result{idx}.jpg")
    shutil.move(pred_image, dest_image)
print("All results saved in the results folder as result1.jpg, result2.jpg, ...")

















# import os

# folder_path = "testing/"  # Change this to your folder path if needed

# # Get all image files (common extensions)
# image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp")
# images = [f for f in os.listdir(folder_path) if f.lower().endswith(image_extensions)]
# images.sort()  # Optional: sort to have a consistent order

# if len(images) != 65:
#     print(f"Warning: Found {len(images)} images, expected 10.")

# for idx, filename in enumerate(images, start=1):
#     ext = os.path.splitext(filename)[1]
#     new_name = f"{idx}{ext}"
#     src = os.path.join(folder_path, filename)
#     dst = os.path.join(folder_path, new_name)
#     os.rename(src, dst)

# print("Renaming complete.")