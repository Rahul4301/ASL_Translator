import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
import numpy as np
import os
from sklearn.neighbors import KNeighborsClassifier
import joblib

def create_knn_model(data_dir='asl_data', model_save_path='asl_knn.joblib'):
    """
    Extracts features from a pre-trained CNN and trains a KNN model.
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # Check for Apple Silicon GPU
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    print(f"Using device: {device}")

    # --- 1. Load pre-trained model as a feature extractor ---
    # Load a pre-trained ResNet-18
    feature_extractor = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    # Remove the final classification layer
    feature_extractor.fc = nn.Identity()
    feature_extractor = feature_extractor.to(device)
    feature_extractor.eval()

    # --- 2. Set up data loading ---
    data_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_path = os.path.join(data_dir, 'asl_alphabet_train', 'asl_alphabet_train')
    if not os.path.exists(train_path):
        print(f"Error: Data directory not found at {train_path}")
        return

    full_train_dataset = datasets.ImageFolder(train_path, data_transform)

    # --- Create a subset of the training data (first 100 images per class) ---
    targets = np.array(full_train_dataset.targets)
    train_indices = []
    for i in range(len(full_train_dataset.classes)):
        class_indices = np.where(targets == i)[0]
        if len(class_indices) > 1000:
            class_indices = class_indices[:1000] # Take the first 1000
        train_indices.extend(class_indices)
    
    train_subset = Subset(full_train_dataset, train_indices)
    dataloader = DataLoader(train_subset, batch_size=32, shuffle=False, num_workers=4)
    print(f"Processing {len(train_subset)} images for KNN model...")

    # --- 3. Extract features from all training images ---
    all_features = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            features = feature_extractor(inputs)
            
            all_features.append(features.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    # Concatenate all batches
    all_features = np.concatenate(all_features)
    all_labels = np.concatenate(all_labels)

    print(f"Extracted features with shape: {all_features.shape}")

    # --- 4. Train and save the KNN model ---
    print("Training KNN model...")
    knn = KNeighborsClassifier(n_neighbors=5, weights='distance', n_jobs=-1)
    knn.fit(all_features, all_labels)

    joblib.dump(knn, model_save_path)
    print(f"KNN model trained and saved to {model_save_path}")
    
    # Also save the class names for the translator app
    class_names = full_train_dataset.classes
    joblib.dump(class_names, 'class_names.joblib')
    print("Class names saved.")


if __name__ == '__main__':
    create_knn_model()