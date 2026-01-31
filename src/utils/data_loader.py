"""Data loading and preprocessing utilities."""

import numpy as np
from keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
from keras.preprocessing.image import ImageDataGenerator


class CIFAR10Loader:
    """CIFAR-10 dataset loader and preprocessor."""
    
    @staticmethod
    def load_data():
        """
        Load and preprocess CIFAR-10 dataset.
        
        Returns:
            Tuple of ((x_train, y_train), (x_test, y_test))
        """
        (x_train, y_train), (x_test, y_test) = cifar10.load_data()
        
        # One-hot encode labels
        y_train = to_categorical(y_train, 10)
        y_test = to_categorical(y_test, 10)
        
        print(f"Input shape: {x_train[0].shape}")
        print(f"Training Set: {len(x_train)} samples")
        print(f"Test Set: {len(x_test)} samples")
        
        return (x_train, y_train), (x_test, y_test)
    
    @staticmethod
    def create_augmenter():
        """
        Create data augmentation generator for training.
        
        Returns:
            ImageDataGenerator configured for CIFAR-10 augmentation
        """
        return ImageDataGenerator(
            width_shift_range=4,
            height_shift_range=4,
            horizontal_flip=True
        )
