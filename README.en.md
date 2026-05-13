# Monkey Recognition System

A monkey image classification and recognition system based on PyTorch and ResNet50, offering training, evaluation, and graphical interface functionalities.

## Project Overview

This project is a deep learning system designed to identify different species of monkeys, utilizing a pre-trained ResNet50 model for transfer learning to classify monkey images. The system includes a complete training pipeline, model evaluation tools, and a user-friendly graphical user interface.

## Features

- **Model Architecture**: Uses a pre-trained ResNet50 model for transfer learning
- **Data Augmentation**: Supports data augmentation methods such as random flipping, rotation, and color jittering
- **Training Monitoring**: Real-time display of training loss, accuracy, and other metrics
- **Model Evaluation**: Generates confusion matrices, classification reports, and other evaluation results
- **Graphical Interface**: Provides a user-friendly GUI for image recognition and feature visualization

## Project Structure

```
.
├── main.py           # Main entry point, contains the Trainer class
├── train.py          # Training configuration and MonkeyTrainer class
├── model.py          # Model architecture definition
├── dataset.py        # Dataset processing
├── evaluate.py       # Model evaluation
├── gui.py            # Graphical user interface
├── best_model.pth    # Trained optimal model
├── monkey/           # Training dataset directory
│   └── monkey_labels.txt
├── testMonkey/       # Test image directory
└── outputs/          # Output results directory
```

## Dependencies

- Python 3.8+
- PyTorch
- TorchVision
- Matplotlib
- NumPy
- Tkinter (for GUI)

Install dependencies:

```bash
pip install torch torchvision matplotlib numpy
```

## Usage

### Command-Line Training

```bash
python train.py
```

### Command-Line Evaluation

```bash
python evaluate.py
```

### Launch Graphical Interface

```bash
python gui.py
```

GUI Features:
- Select local images for recognition
- View recognition results and confidence scores
- Visualize feature distributions
- Display confusion matrices
- View training history curves

## Dataset Format

Training data is stored in the `monkey/` directory, with each subdirectory representing a monkey class named after its label. Class labels are defined in the `monkey/monkey_labels.txt` file.

## Model Performance

After training, the optimal model is saved as `best_model.pth` and can be loaded for inference and prediction.

## License

This project is intended solely for learning and research purposes.