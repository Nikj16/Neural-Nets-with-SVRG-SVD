"""Custom Keras callbacks for training."""

from keras.callbacks import Callback


class LossHistory(Callback):
    """Records batch-wise loss during training."""
    
    def on_train_begin(self, logs=None):
        """Initialize loss list at training start."""
        self.losses = []
    
    def on_batch_end(self, batch, logs=None):
        """Record loss after each batch."""
        if logs is None:
            logs = {}
        self.losses.append(logs.get('loss'))
    
    def clear_history(self):
        """Clear recorded losses for new epoch."""
        self.losses = []
