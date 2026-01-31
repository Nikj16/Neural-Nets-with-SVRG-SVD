"""Train LeNet-5 with SVRG optimizer."""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from keras.optimizers import SGD
from sklearn.utils import shuffle
import matplotlib.pyplot as plt

from src.models.lenet import LeNetBuilder
from src.optimizers.svrg import SVRGLoss
from src.utils.data_loader import CIFAR10Loader
from src.utils.callbacks import LossHistory
from src.utils.metrics import VarianceTracker
from src.config import TrainingConfig


def main():
    """Main training loop for LeNet with SVRG."""
    # Create output directories
    config = TrainingConfig()
    config.create_directories()
    
    # Load data
    print("Loading CIFAR-10 dataset...")
    (x_train, y_train), (x_test, y_test) = CIFAR10Loader.load_data()
    datagen = CIFAR10Loader.create_augmenter()
    
    # Build models (trainable and frozen for SVRG)
    print("\nBuilding LeNet-5 (Modern) models...")
    model_trainable = LeNetBuilder.modern(trainable=True)
    model_frozen = LeNetBuilder.modern(trainable=False)
    model_trainable.summary()
    
    # Training setup
    learning_rate = config.INITIAL_LR
    history = LossHistory()
    variance_tracker = VarianceTracker(
        output_file=f'{config.LOGS_DIR}/lenet_svrg_variance.txt'
    )
    
    # Training loop
    print(f"\nTraining for {config.NUM_EPOCHS} epochs with SVRG...")
    for epoch in range(config.NUM_EPOCHS):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{config.NUM_EPOCHS}")
        print(f"{'='*60}")
        
        # Shuffle and augment data
        x_train, y_train = shuffle(x_train, y_train)
        x_train_aug, y_train_aug = next(datagen.flow(
            x_train, y_train, batch_size=len(x_train)
        ))
        
        # Learning rate schedule
        if epoch in config.LR_DECAY_EPOCHS:
            learning_rate *= config.LR_DECAY_FACTOR
            print(f"Learning rate decayed to: {learning_rate}")
        
        sgd = SGD(lr=learning_rate, momentum=config.MOMENTUM)
        
        # SVRG Phase 1: Snapshot gradient
        print("Phase 1: Computing snapshot gradients...")
        model_frozen.set_weights(model_trainable.get_weights())
        model_frozen.compile(loss='categorical_crossentropy', optimizer=sgd)
        
        history.clear_history()
        model_frozen.fit(x=x_train_aug, y=y_train_aug,
                        batch_size=config.BATCH_SIZE,
                        callbacks=[history], shuffle=False, verbose=0)
        
        snap_loss_batch = history.losses
        snap_loss_whole = sum(snap_loss_batch) / len(snap_loss_batch)
        print(f"Snapshot loss (full): {snap_loss_whole:.4f}")
        
        # SVRG Phase 2: Variance-reduced updates
        print("Phase 2: Training with variance-reduced gradients...")
        svrg_loss = SVRGLoss(snap_loss_whole, snap_loss_batch)
        model_trainable.compile(loss=svrg_loss, optimizer=sgd, metrics=['accuracy'])
        
        history.clear_history()
        model_trainable.fit(x=x_train_aug, y=y_train_aug,
                           batch_size=config.BATCH_SIZE,
                           callbacks=[history], shuffle=False, verbose=1)
        
        # Track variance
        var = variance_tracker.record_epoch_variance(history.losses)
        print(f"Epoch variance: {var:.6f}")
        
        # Evaluate
        test_loss, test_acc = model_trainable.evaluate(
            x=x_test, y=y_test, batch_size=config.BATCH_SIZE, verbose=0
        )
        print(f"Test accuracy: {test_acc:.4f}, Test loss: {test_loss:.4f}")
    
    variance_tracker.close()
    
    # Save model
    model_trainable.save(f'{config.MODELS_DIR}/lenet_svrg_final.h5')
    print(f"\nModel saved to {config.MODELS_DIR}/lenet_svrg_final.h5")
    
    # Plot results
    plt.figure(figsize=(10, 6))
    plt.plot(variance_tracker.epoch_variances)
    plt.xlabel('Epoch')
    plt.ylabel('Gradient Variance')
    plt.title('LeNet-5 SVRG: Gradient Variance per Epoch')
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{config.PLOTS_DIR}/lenet_svrg_variance.png', dpi=300, bbox_inches='tight')
    print(f"Variance plot saved to {config.PLOTS_DIR}/lenet_svrg_variance.png")
    plt.show()


if __name__ == '__main__':
    main()
