from ultralytics import YOLO

def main():
    model = YOLO("yolo11l.pt")

    model.train(
        data="E:/Python/vehicle tracking new/data.yaml",
        epochs=50,
        imgsz=640,
        batch=8,
        device=0,
        workers=0
    )

if __name__ == "__main__":
    main()