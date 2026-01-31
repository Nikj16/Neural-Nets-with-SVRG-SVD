"""LeNet-5 architecture for CIFAR-10 classification."""

from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, BatchNormalization


class LeNetBuilder:
    """Factory for building LeNet variants."""
    
    @staticmethod
    def original(trainable=True, input_shape=(32, 32, 3), num_classes=10):
        """
        Build original LeNet with sigmoid activations.
        
        Args:
            trainable: Whether layers should be trainable
            input_shape: Input image shape
            num_classes: Number of output classes
        
        Returns:
            Keras Sequential model
        """
        model = Sequential([
            Conv2D(6, (5, 5), activation='sigmoid', input_shape=input_shape, trainable=trainable),
            MaxPooling2D(pool_size=(2, 2)),
            Conv2D(16, (5, 5), activation='sigmoid', trainable=trainable),
            MaxPooling2D(pool_size=(2, 2), trainable=trainable),
            Flatten(),
            Dense(120, activation='sigmoid', trainable=trainable),
            Dense(84, activation='sigmoid', trainable=trainable),
            Dense(num_classes, activation='softmax', trainable=trainable)
        ])
        return model
    
    @staticmethod
    def modern(trainable=True, input_shape=(32, 32, 3), num_classes=10):
        """
        Build modern LeNet with ReLU and Batch Normalization.
        
        Args:
            trainable: Whether layers should be trainable
            input_shape: Input image shape
            num_classes: Number of output classes
        
        Returns:
            Keras Sequential model
        """
        model = Sequential([
            Conv2D(6, (5, 5), activation='relu', input_shape=input_shape, trainable=trainable),
            MaxPooling2D(pool_size=(2, 2)),
            BatchNormalization(axis=-1, momentum=0.99, epsilon=0.001, 
                             center=False, scale=False, name='BN1'),
            Conv2D(16, (5, 5), activation='relu', trainable=trainable),
            MaxPooling2D(pool_size=(2, 2), trainable=trainable),
            BatchNormalization(axis=-1, momentum=0.99, epsilon=0.001, 
                             center=False, scale=False, name='BN2'),
            Flatten(),
            Dense(120, activation='relu', trainable=trainable),
            Dense(84, activation='relu', trainable=trainable),
            Dense(num_classes, activation='softmax', trainable=trainable)
        ])
        return model
