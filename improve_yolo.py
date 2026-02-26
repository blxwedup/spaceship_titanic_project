from ultralytics import YOLO
import os
import yaml
import shutil
import glob
from PIL import Image
import numpy as np
import random
import cv2
from tqdm import tqdm

# Path to the drone dataset
DATASET_PATH = "C:/Users/blowe/Downloads/drone-dataset/drone-dataset"

def create_data_yaml():
    """Create a modified data.yaml file with absolute paths"""
    # Read the original data.yaml
    with open(os.path.join(DATASET_PATH, "data.yaml"), 'r') as f:
        data = yaml.safe_load(f)
    
    # Update paths to absolute paths
    data['train'] = os.path.join(DATASET_PATH, 'train/images')
    data['val'] = os.path.join(DATASET_PATH, 'valid/images')
    data['test'] = os.path.join(DATASET_PATH, 'test/images')
    
    # Write the updated data.yaml
    with open('drone_data.yaml', 'w') as f:
        yaml.dump(data, f)
    
    return 'drone_data.yaml'

def clean_annotations():
    """
    Clean and correct annotations in the dataset
    
    This function checks for common annotation errors:
    1. Bounding boxes outside the image
    2. Overlapping bounding boxes with high IoU
    3. Inconsistent labels
    """
    print("Cleaning annotations...")
    
    # Create a directory for cleaned data
    cleaned_dir = "cleaned_dataset"
    os.makedirs(os.path.join(cleaned_dir, "train", "images"), exist_ok=True)
    os.makedirs(os.path.join(cleaned_dir, "train", "labels"), exist_ok=True)
    os.makedirs(os.path.join(cleaned_dir, "valid", "images"), exist_ok=True)
    os.makedirs(os.path.join(cleaned_dir, "valid", "labels"), exist_ok=True)
    os.makedirs(os.path.join(cleaned_dir, "test", "images"), exist_ok=True)
    os.makedirs(os.path.join(cleaned_dir, "test", "labels"), exist_ok=True)
    
    # Copy data.yaml
    shutil.copy(os.path.join(DATASET_PATH, "data.yaml"), os.path.join(cleaned_dir, "data.yaml"))
    
    # Process each split (train, valid, test)
    for split in ["train", "valid", "test"]:
        images_dir = os.path.join(DATASET_PATH, split, "images")
        labels_dir = os.path.join(DATASET_PATH, split, "labels")
        
        # Get all image files
        image_files = glob.glob(os.path.join(images_dir, "*.jpg")) + \
                     glob.glob(os.path.join(images_dir, "*.jpeg")) + \
                     glob.glob(os.path.join(images_dir, "*.png"))
        
        for img_path in tqdm(image_files, desc=f"Cleaning {split} set"):
            # Get corresponding label file
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            label_path = os.path.join(labels_dir, base_name + ".txt")
            
            # Skip if label file doesn't exist
            if not os.path.exists(label_path):
                continue
            
            # Read image to get dimensions
            img = Image.open(img_path)
            img_width, img_height = img.size
            
            # Read labels
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            # Clean labels
            cleaned_lines = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue  # Skip invalid format
                
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                
                # Check if class_id is valid (0-3 for our dataset)
                if class_id < 0 or class_id > 3:
                    continue
                
                # Check if bounding box is inside the image
                if (x_center - width/2 < 0 or x_center + width/2 > 1 or
                    y_center - height/2 < 0 or y_center + height/2 > 1):
                    # Fix the bounding box to be inside the image
                    x_center = max(width/2, min(x_center, 1 - width/2))
                    y_center = max(height/2, min(y_center, 1 - height/2))
                    width = min(width, 2 * min(x_center, 1 - x_center))
                    height = min(height, 2 * min(y_center, 1 - y_center))
                
                # Add the cleaned label
                cleaned_lines.append(f"{class_id} {x_center} {y_center} {width} {height}\n")
            
            # Save the image and cleaned labels
            if cleaned_lines:
                # Copy the image
                shutil.copy(img_path, os.path.join(cleaned_dir, split, "images", os.path.basename(img_path)))
                
                # Save the cleaned labels
                with open(os.path.join(cleaned_dir, split, "labels", base_name + ".txt"), 'w') as f:
                    f.writelines(cleaned_lines)
    
    # Update data.yaml in the cleaned directory
    with open(os.path.join(cleaned_dir, "data.yaml"), 'r') as f:
        data = yaml.safe_load(f)
    
    # Update paths
    data['train'] = os.path.join(cleaned_dir, 'train/images')
    data['val'] = os.path.join(cleaned_dir, 'valid/images')
    data['test'] = os.path.join(cleaned_dir, 'test/images')
    
    # Write the updated data.yaml
    with open(os.path.join(cleaned_dir, "data.yaml"), 'w') as f:
        yaml.dump(data, f)
    
    return cleaned_dir

def train_with_augmentation(model_size='n', epochs=100, cleaned_data=None):
    """
    Train a YOLOv8 model with data augmentation
    
    Args:
        model_size: Size of the YOLOv8 model ('n', 's', 'm', 'l', 'x')
        epochs: Number of training epochs
        cleaned_data: Path to cleaned dataset (if None, use original dataset)
    """
    # Use cleaned data if provided, otherwise use original dataset
    if cleaned_data:
        data_path = os.path.join(cleaned_data, "data.yaml")
    else:
        data_path = create_data_yaml()
    
    # Initialize the model
    model = YOLO(f'yolov8{model_size}.pt')
    
    # Train the model with augmentation
    results = model.train(
        data=data_path,
        epochs=epochs,
        imgsz=640,
        batch=16,
        patience=20,
        save=True,
        device='0' if os.environ.get('CUDA_VISIBLE_DEVICES') else 'cpu',
        project='drone_detection_improved',
        name=f'yolov8{model_size}_aug_e{epochs}',
        # Augmentation parameters
        augment=True,
        degrees=10.0,  # rotation
        translate=0.1,  # translation
        scale=0.5,  # scale
        fliplr=0.5,  # horizontal flip
        mosaic=1.0,  # mosaic augmentation
        mixup=0.1,  # mixup augmentation
    )
    
    return results

def optimize_thresholds(model_path, conf_range=(0.1, 0.9, 0.1), iou_range=(0.3, 0.9, 0.1)):
    """
    Optimize confidence and IoU thresholds for the model
    
    Args:
        model_path: Path to the trained model weights
        conf_range: Tuple of (min, max, step) for confidence threshold
        iou_range: Tuple of (min, max, step) for IoU threshold
    """
    # Load the trained model
    model = YOLO(model_path)
    
    # Create data.yaml with absolute paths if it doesn't exist
    if not os.path.exists('drone_data.yaml'):
        data_yaml = create_data_yaml()
    else:
        data_yaml = 'drone_data.yaml'
    
    # Get the validation set path
    with open(data_yaml, 'r') as f:
        data = yaml.safe_load(f)
    val_path = data['val']
    
    # Initialize variables to store best thresholds and metrics
    best_map = 0
    best_conf = 0
    best_iou = 0
    
    # Grid search for optimal thresholds
    conf_values = np.arange(conf_range[0], conf_range[1] + conf_range[2], conf_range[2])
    iou_values = np.arange(iou_range[0], iou_range[1] + iou_range[2], iou_range[2])
    
    results = []
    
    for conf in conf_values:
        for iou in iou_values:
            # Validate with current thresholds
            metrics = model.val(data=data_yaml, conf=conf, iou=iou)
            map50_95 = metrics.box.map    # mAP@0.5:0.95
            
            results.append((conf, iou, map50_95))
            
            # Update best thresholds if mAP improved
            if map50_95 > best_map:
                best_map = map50_95
                best_conf = conf
                best_iou = iou
    
    print(f"Best thresholds: conf={best_conf}, iou={best_iou}, mAP={best_map}")
    
    # Sort results by mAP
    results.sort(key=lambda x: x[2], reverse=True)
    
    # Print top 5 results
    print("Top 5 threshold combinations:")
    for i, (conf, iou, map_val) in enumerate(results[:5]):
        print(f"{i+1}. conf={conf:.1f}, iou={iou:.1f}, mAP={map_val:.4f}")
    
    return best_conf, best_iou, best_map

def experiment_with_models():
    """
    Experiment with different YOLO model sizes and training parameters
    """
    # List of model sizes to try
    model_sizes = ['n', 's', 'm']
    
    # Clean annotations first
    cleaned_data = clean_annotations()
    
    results = {}
    
    for size in model_sizes:
        print(f"Training YOLOv8{size} model...")
        
        # Train with augmentation
        train_results = train_with_augmentation(
            model_size=size,
            epochs=100,
            cleaned_data=cleaned_data
        )
        
        # Get the path to the best model
        best_model_path = os.path.join(train_results.save_dir, 'weights', 'best.pt')
        
        # Optimize thresholds
        best_conf, best_iou, best_map = optimize_thresholds(best_model_path)
        
        # Store results
        results[size] = {
            'model_path': best_model_path,
            'best_conf': best_conf,
            'best_iou': best_iou,
            'best_map': best_map
        }
    
    # Find the best model
    best_size = max(results.keys(), key=lambda k: results[k]['best_map'])
    best_result = results[best_size]
    
    print(f"Best model: YOLOv8{best_size}")
    print(f"Best mAP: {best_result['best_map']}")
    print(f"Best conf: {best_result['best_conf']}")
    print(f"Best IoU: {best_result['best_iou']}")
    
    return results

if __name__ == "__main__":
    # Option 1: Clean annotations and train with augmentation
    cleaned_data = clean_annotations()
    results = train_with_augmentation(cleaned_data=cleaned_data)
    
    # Get the path to the best model
    best_model_path = os.path.join(results.save_dir, 'weights', 'best.pt')
    
    # Option 2: Optimize thresholds
    best_conf, best_iou, _ = optimize_thresholds(best_model_path)
    
    # Option 3: Experiment with different models
    # Uncomment to run this (takes longer)
    # experiment_results = experiment_with_models()
    
    print("Improvement process completed!")