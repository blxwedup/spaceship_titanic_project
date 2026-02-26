import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import yaml
import cv2
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import confusion_matrix
import seaborn as sns

# Path to the drone dataset
DATASET_PATH = "C:/Users/blowe/Downloads/drone-dataset/drone-dataset"

def load_class_names():
    """Load class names from data.yaml"""
    with open(os.path.join(DATASET_PATH, "data.yaml"), 'r') as f:
        data = yaml.safe_load(f)
    return data['names']

def plot_training_results(results_dir):
    """
    Plot training metrics from results.csv
    
    Args:
        results_dir: Directory containing results.csv
    """
    results_csv = os.path.join(results_dir, 'results.csv')
    
    if not os.path.exists(results_csv):
        print(f"Results file not found: {results_csv}")
        return
    
    # Load results
    results = pd.read_csv(results_csv)
    
    # Create figure with subplots
    fig, axs = plt.subplots(2, 3, figsize=(18, 10))
    
    # Plot training and validation loss
    axs[0, 0].plot(results['epoch'], results['train/box_loss'], label='train')
    axs[0, 0].plot(results['epoch'], results['val/box_loss'], label='val')
    axs[0, 0].set_title('Box Loss')
    axs[0, 0].set_xlabel('Epoch')
    axs[0, 0].set_ylabel('Loss')
    axs[0, 0].legend()
    
    # Plot classification loss
    axs[0, 1].plot(results['epoch'], results['train/cls_loss'], label='train')
    axs[0, 1].plot(results['epoch'], results['val/cls_loss'], label='val')
    axs[0, 1].set_title('Classification Loss')
    axs[0, 1].set_xlabel('Epoch')
    axs[0, 1].set_ylabel('Loss')
    axs[0, 1].legend()
    
    # Plot dfl loss (distribution focal loss)
    axs[0, 2].plot(results['epoch'], results['train/dfl_loss'], label='train')
    axs[0, 2].plot(results['epoch'], results['val/dfl_loss'], label='val')
    axs[0, 2].set_title('DFL Loss')
    axs[0, 2].set_xlabel('Epoch')
    axs[0, 2].set_ylabel('Loss')
    axs[0, 2].legend()
    
    # Plot mAP@0.5
    axs[1, 0].plot(results['epoch'], results['metrics/mAP50(B)'])
    axs[1, 0].set_title('mAP@0.5')
    axs[1, 0].set_xlabel('Epoch')
    axs[1, 0].set_ylabel('mAP')
    
    # Plot mAP@0.5:0.95
    axs[1, 1].plot(results['epoch'], results['metrics/mAP50-95(B)'])
    axs[1, 1].set_title('mAP@0.5:0.95')
    axs[1, 1].set_xlabel('Epoch')
    axs[1, 1].set_ylabel('mAP')
    
    # Plot precision and recall
    axs[1, 2].plot(results['epoch'], results['metrics/precision(B)'], label='precision')
    axs[1, 2].plot(results['epoch'], results['metrics/recall(B)'], label='recall')
    axs[1, 2].set_title('Precision and Recall')
    axs[1, 2].set_xlabel('Epoch')
    axs[1, 2].set_ylabel('Value')
    axs[1, 2].legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'training_metrics.png'))
    plt.close()
    
    print(f"Training metrics plot saved to {os.path.join(results_dir, 'training_metrics.png')}")
    
    # Return final metrics
    final_metrics = results.iloc[-1].to_dict()
    return final_metrics

def analyze_class_performance(model_path):
    """
    Analyze model performance for each class
    
    Args:
        model_path: Path to the trained model weights
    """
    # Load the model
    model = YOLO(model_path)
    
    # Create data.yaml with absolute paths if it doesn't exist
    if not os.path.exists('drone_data.yaml'):
        with open(os.path.join(DATASET_PATH, "data.yaml"), 'r') as f:
            data = yaml.safe_load(f)
        
        # Update paths to absolute paths
        data['train'] = os.path.join(DATASET_PATH, 'train/images')
        data['val'] = os.path.join(DATASET_PATH, 'valid/images')
        data['test'] = os.path.join(DATASET_PATH, 'test/images')
        
        # Write the updated data.yaml
        with open('drone_data.yaml', 'w') as f:
            yaml.dump(data, f)
        
        data_yaml = 'drone_data.yaml'
    else:
        data_yaml = 'drone_data.yaml'
    
    # Validate the model to get per-class metrics
    results = model.val(data=data_yaml, verbose=True)
    
    # Get class names
    class_names = load_class_names()
    
    # Extract per-class metrics
    class_metrics = {}
    for i, name in enumerate(class_names):
        if hasattr(results, 'classes') and i < len(results.classes):
            class_metrics[name] = {
                'precision': results.classes[i].precision,
                'recall': results.classes[i].recall,
                'mAP50': results.classes[i].map50,
                'mAP50-95': results.classes[i].map
            }
    
    # Plot per-class metrics
    if class_metrics:
        # Create a dataframe for easier plotting
        df = pd.DataFrame(class_metrics).T
        
        # Plot
        fig, axs = plt.subplots(2, 2, figsize=(14, 10))
        
        # Precision
        df['precision'].plot(kind='bar', ax=axs[0, 0])
        axs[0, 0].set_title('Precision by Class')
        axs[0, 0].set_ylim(0, 1)
        
        # Recall
        df['recall'].plot(kind='bar', ax=axs[0, 1])
        axs[0, 1].set_title('Recall by Class')
        axs[0, 1].set_ylim(0, 1)
        
        # mAP50
        df['mAP50'].plot(kind='bar', ax=axs[1, 0])
        axs[1, 0].set_title('mAP@0.5 by Class')
        axs[1, 0].set_ylim(0, 1)
        
        # mAP50-95
        df['mAP50-95'].plot(kind='bar', ax=axs[1, 1])
        axs[1, 1].set_title('mAP@0.5:0.95 by Class')
        axs[1, 1].set_ylim(0, 1)
        
        plt.tight_layout()
        
        # Save the plot
        save_dir = os.path.dirname(model_path)
        plt.savefig(os.path.join(save_dir, 'class_performance.png'))
        plt.close()
        
        print(f"Class performance plot saved to {os.path.join(save_dir, 'class_performance.png')}")
    
    return class_metrics

def visualize_predictions(model_path, num_samples=10):
    """
    Visualize model predictions on random test samples
    
    Args:
        model_path: Path to the trained model weights
        num_samples: Number of samples to visualize
    """
    # Load the model
    model = YOLO(model_path)
    
    # Get class names
    class_names = load_class_names()
    
    # Get test images
    test_images_dir = os.path.join(DATASET_PATH, 'test/images')
    test_images = glob.glob(os.path.join(test_images_dir, '*.jpg')) + \
                 glob.glob(os.path.join(test_images_dir, '*.jpeg')) + \
                 glob.glob(os.path.join(test_images_dir, '*.png'))
    
    # Select random samples
    if len(test_images) > num_samples:
        test_images = np.random.choice(test_images, num_samples, replace=False)
    
    # Create directory for visualization
    save_dir = os.path.join(os.path.dirname(model_path), 'visualizations')
    os.makedirs(save_dir, exist_ok=True)
    
    # Run inference and visualize
    for img_path in test_images:
        # Run inference
        results = model.predict(img_path)
        
        # Get the result
        result = results[0]
        
        # Load the image
        img = Image.open(img_path)
        draw = ImageDraw.Draw(img)
        
        # Get predictions
        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confs = result.boxes.conf.cpu().numpy()
        
        # Draw predictions
        for box, cls, conf in zip(boxes, classes, confs):
            x1, y1, x2, y2 = box
            class_name = class_names[cls]
            
            # Draw bounding box
            draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
            
            # Draw label
            label = f"{class_name}: {conf:.2f}"
            draw.text((x1, y1 - 10), label, fill="red")
        
        # Save the image
        base_name = os.path.basename(img_path)
        save_path = os.path.join(save_dir, f"pred_{base_name}")
        img.save(save_path)
    
    print(f"Visualizations saved to {save_dir}")

def compare_models(model_paths, names=None):
    """
    Compare multiple models' performance
    
    Args:
        model_paths: List of paths to model weights
        names: List of model names (if None, use filenames)
    """
    if names is None:
        names = [os.path.basename(path).split('.')[0] for path in model_paths]
    
    # Create data.yaml with absolute paths if it doesn't exist
    if not os.path.exists('drone_data.yaml'):
        with open(os.path.join(DATASET_PATH, "data.yaml"), 'r') as f:
            data = yaml.safe_load(f)
        
        # Update paths to absolute paths
        data['train'] = os.path.join(DATASET_PATH, 'train/images')
        data['val'] = os.path.join(DATASET_PATH, 'valid/images')
        data['test'] = os.path.join(DATASET_PATH, 'test/images')
        
        # Write the updated data.yaml
        with open('drone_data.yaml', 'w') as f:
            yaml.dump(data, f)
        
        data_yaml = 'drone_data.yaml'
    else:
        data_yaml = 'drone_data.yaml'
    
    # Validate each model
    results = []
    for model_path, name in zip(model_paths, names):
        # Load the model
        model = YOLO(model_path)
        
        # Validate
        val_results = model.val(data=data_yaml)
        
        # Store results
        results.append({
            'name': name,
            'mAP50': val_results.box.map50,
            'mAP50-95': val_results.box.map,
            'precision': val_results.box.precision,
            'recall': val_results.box.recall
        })
    
    # Create a dataframe
    df = pd.DataFrame(results)
    
    # Plot comparison
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    
    # mAP50
    df.plot(x='name', y='mAP50', kind='bar', ax=axs[0, 0])
    axs[0, 0].set_title('mAP@0.5')
    axs[0, 0].set_ylim(0, 1)
    
    # mAP50-95
    df.plot(x='name', y='mAP50-95', kind='bar', ax=axs[0, 1])
    axs[0, 1].set_title('mAP@0.5:0.95')
    axs[0, 1].set_ylim(0, 1)
    
    # Precision
    df.plot(x='name', y='precision', kind='bar', ax=axs[1, 0])
    axs[1, 0].set_title('Precision')
    axs[1, 0].set_ylim(0, 1)
    
    # Recall
    df.plot(x='name', y='recall', kind='bar', ax=axs[1, 1])
    axs[1, 1].set_title('Recall')
    axs[1, 1].set_ylim(0, 1)
    
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('model_comparison.png')
    plt.close()
    
    print(f"Model comparison plot saved to model_comparison.png")
    
    return df

def analyze_confusion_matrix(model_path):
    """
    Analyze confusion matrix for the model
    
    Args:
        model_path: Path to the trained model weights
    """
    # Load the model
    model = YOLO(model_path)
    
    # Get class names
    class_names = load_class_names()
    
    # Get validation images and labels
    val_images_dir = os.path.join(DATASET_PATH, 'valid/images')
    val_labels_dir = os.path.join(DATASET_PATH, 'valid/labels')
    
    val_images = glob.glob(os.path.join(val_images_dir, '*.jpg')) + \
                glob.glob(os.path.join(val_images_dir, '*.jpeg')) + \
                glob.glob(os.path.join(val_images_dir, '*.png'))
    
    # Initialize arrays for true and predicted labels
    y_true = []
    y_pred = []
    
    # Run inference on validation set
    for img_path in val_images:
        # Get corresponding label file
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(val_labels_dir, base_name + ".txt")
        
        # Skip if label file doesn't exist
        if not os.path.exists(label_path):
            continue
        
        # Read true labels
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        true_classes = [int(line.strip().split()[0]) for line in lines]
        
        # Run inference
        results = model.predict(img_path)
        result = results[0]
        
        # Get predicted classes
        pred_classes = result.boxes.cls.cpu().numpy().astype(int).tolist()
        
        # Add to arrays
        y_true.extend(true_classes)
        y_pred.extend(pred_classes)
    
    # Create confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    
    # Normalize confusion matrix
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Normalized Confusion Matrix')
    
    # Save the plot
    save_dir = os.path.dirname(model_path)
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'))
    plt.close()
    
    print(f"Confusion matrix saved to {os.path.join(save_dir, 'confusion_matrix.png')}")
    
    return cm, cm_norm

if __name__ == "__main__":
    # Path to the trained model
    model_path = "drone_detection/yolov8n_e50/weights/best.pt"
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        exit(1)
    
    # Plot training results
    results_dir = os.path.dirname(os.path.dirname(model_path))
    final_metrics = plot_training_results(results_dir)
    
    # Analyze class performance
    class_metrics = analyze_class_performance(model_path)
    
    # Visualize predictions
    visualize_predictions(model_path, num_samples=5)
    
    # Analyze confusion matrix
    cm, cm_norm = analyze_confusion_matrix(model_path)
    
    # Print summary
    print("\nModel Performance Summary:")
    print(f"mAP@0.5: {final_metrics['metrics/mAP50(B)']:.4f}")
    print(f"mAP@0.5:0.95: {final_metrics['metrics/mAP50-95(B)']:.4f}")
    print(f"Precision: {final_metrics['metrics/precision(B)']:.4f}")
    print(f"Recall: {final_metrics['metrics/recall(B)']:.4f}")
    
    # Compare with improved model if available
    improved_model_path = "drone_detection_improved/yolov8n_aug_e100/weights/best.pt"
    if os.path.exists(improved_model_path):
        print("\nComparing original and improved models:")
        comparison = compare_models(
            [model_path, improved_model_path],
            ["Original", "Improved"]
        )
        print(comparison)