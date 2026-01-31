"""ResNet-110 implementation for CIFAR-10."""

import keras
from keras.layers import Conv2D, BatchNormalization, Activation
from keras.layers import AveragePooling2D, Input, Flatten, Dense
from keras.models import Model
from keras.regularizers import l2


class ResNetBuilder:
    """Factory for building ResNet architectures."""
    
    @staticmethod
    def _resnet_block(inputs, trainable, num_filters=16, kernel_size=3,
                     strides=1, activation='relu', batch_norm=True, conv_first=True):
        """
        Build a single ResNet convolutional block.
        
        Args:
            inputs: Input tensor
            trainable: Whether layer should be trainable
            num_filters: Number of Conv2D filters
            kernel_size: Conv2D kernel dimensions
            strides: Conv2D stride dimensions
            activation: Activation function name
            batch_norm: Whether to include batch normalization
            conv_first: conv-bn-activation (True) or bn-activation-conv (False)
        
        Returns:
            Output tensor
        """
        conv = Conv2D(num_filters, kernel_size=kernel_size, strides=strides,
                     padding='same', kernel_initializer='he_normal',
                     kernel_regularizer=l2(1e-4), trainable=trainable)
        
        x = inputs
        if conv_first:
            x = conv(x)
            if batch_norm:
                x = BatchNormalization()(x)
            if activation is not None:
                x = Activation(activation)(x)
        else:
            if batch_norm:
                x = BatchNormalization()(x)
            if activation is not None:
                x = Activation(activation)(x)
            x = conv(x)
        return x
    
    @staticmethod
    def resnet110(trainable=True, input_shape=(32, 32, 3), depth=110, num_classes=10):
        """
        Build ResNet-110 model for CIFAR-10.
        
        Args:
            trainable: Whether layers should be trainable
            input_shape: Input image shape
            depth: Network depth (should be 6n+2)
            num_classes: Number of output classes
        
        Returns:
            Keras Model instance
        """
        if (depth - 2) % 6 != 0:
            raise ValueError('depth should be 6n+2 (eg 20, 32, 44, 110)')
        
        num_filters = 16
        num_res_blocks = int((depth - 2) / 6)
        
        inputs = Input(shape=input_shape)
        x = ResNetBuilder._resnet_block(inputs=inputs, trainable=trainable)
        
        # Stack residual units
        for stack in range(3):
            for res_block in range(num_res_blocks):
                strides = 1
                if stack > 0 and res_block == 0:
                    strides = 2
                
                y = ResNetBuilder._resnet_block(
                    inputs=x, trainable=trainable, 
                    num_filters=num_filters, strides=strides
                )
                y = ResNetBuilder._resnet_block(
                    inputs=y, trainable=trainable,
                    num_filters=num_filters, activation=None
                )
                
                if stack > 0 and res_block == 0:
                    x = ResNetBuilder._resnet_block(
                        inputs=x, trainable=trainable,
                        num_filters=num_filters, kernel_size=1,
                        strides=strides, activation=None, batch_norm=False
                    )
                
                x = keras.layers.add([x, y])
                x = Activation('relu')(x)
            num_filters *= 2
        
        # Classifier
        x = AveragePooling2D(pool_size=8)(x)
        y = Flatten()(x)
        outputs = Dense(num_classes, activation='softmax',
                       kernel_initializer='he_normal')(y)
        
        return Model(inputs=inputs, outputs=outputs)
