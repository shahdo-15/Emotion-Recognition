# Emotion-Recognition
Environment Setup & Dataset ExplorationCompute & Storage Setup:

Configured PyTorch to use a GPU (cuda / Tesla T4) and included Google Drive mounting (drive.mount('/content/drive')) for persistent storage.Dataset Acquisition: Downloaded two facial expression datasets via kagglehub (jonathanoheix/face-expression-recognition-dataset and shuvoalok/raf-db-dataset) and copied them into /content/ (encountering a FileExistsError when copying /content/raf-db-dataset a second time).Data Inspection & Visualization: Defined a plot_dist function using plotly.express to plot horizontal bar charts of class distributions, checked dataset sizes and class_to_idx mappings, and displayed sample training images with their labels.   

Custom CNN Experiments (# code V1 & Without any data pre-processing)Data Pipeline:


Loaded train and validation images from /content/face-expression-recognition-dataset/images using ImageFolder and DataLoader (batch_size=32, num_workers=4, pin_memory=True). Images were resized to 64x64, converted to tensors, and normalized with standard ImageNet mean and standard deviation ([0.485, 0.456, 0.406] and [0.229, 0.224, 0.225]), while extra augmentations (flip, rotation, color jitter, autocontrast, and Gaussian blur) were commented out or omitted.Model Architecture (Model): Built a custom convolutional neural network consisting of three convolutional blocks—each containing two 3x3 Conv2d layers, BatchNorm2d, ReLU activations, and a 2x2 MaxPool2d layer (configured with 32, 64, and 128 hidden channels)—followed by a classification head (Flatten, Linear with 256 hidden units, ReLU, Dropout(0.3), and an output Linear layer).Training & Checkpointing: Used CrossEntropyLoss, Adam (lr=0.0001, weight_decay=1e-5), and a ReduceLROnPlateau learning rate scheduler, along with save_checkpoint and load_checkpoint helpers to resume training and save the best model weights (60 epochs configured in V1 and 40 epochs in the second run).Evaluation & Inference: Evaluated test set accuracy on test_dataloader_simple and plotted random validation/test predictions showing true versus predicted emotion labels.   

Pretrained ResNet-34 on RAF-DB (# model 2)
Data Loaders & Augmentation: Created trainset and validset from /content/raf-db-dataset/DATASET/train and /content/raf-db-dataset/DATASET/test (ImageFolder) with RandomHorizontalFlip(p=0.5), RandomRotation((-20, +20)), and ToTensor() on the training set, and ToTensor() on the validation set (BATCH_SIZE=32).

Model Definition (ResNetModel): Used timm.create_model('resnet34', pretrained=True, num_classes=7) (stored under self.eff_net) to return logits and compute CrossEntropyLoss when ground-truth labels are passed.

Training Loop & Checkpoints: Trained with Adam (lr=0.001), tqdm progress bars, and a custom multiclass_accuracy metric over a 20-epoch range (range(EPOCHS, EPOCHS+20)), saving checkpoints and the weights achieving the lowest validation loss to /content/resnet.

Validation & Custom Folder Inference: Loaded best-resnet-weights.pt to predict and display random validation samples, and implemented a CustomImageDataset + test_model_on_directory_and_display pipeline to run inference (48x48 resize + normalization) and visualize predictions on images in /content/test.   
Another_copy_of_Emotion_Recognition(1).ipynb
