"""Training configuration parameters."""

import os


class TrainingConfig:
    """Default training hyperparameters and paths."""
    
    # Data parameters
    BATCH_SIZE = 100
    NUM_CLASSES = 10
    INPUT_SHAPE = (32, 32, 3)
    
    # Training parameters
    NUM_EPOCHS = 250
    INITIAL_LR = 0.1
    MOMENTUM = 0.9
    
    # Learning rate schedule
    LR_DECAY_EPOCHS = [150, 220]
    LR_DECAY_FACTOR = 0.1
    
    # Output paths
    RESULTS_DIR = 'results'
    LOGS_DIR = 'results/logs'
    MODELS_DIR = 'results/models'
    PLOTS_DIR = 'results/plots'
    
    @classmethod
    def create_directories(cls):
        """Create output directories if they don't exist."""
        os.makedirs(cls.RESULTS_DIR, exist_ok=True)
        os.makedirs(cls.LOGS_DIR, exist_ok=True)
        os.makedirs(cls.MODELS_DIR, exist_ok=True)
        os.makedirs(cls.PLOTS_DIR, exist_ok=True)
