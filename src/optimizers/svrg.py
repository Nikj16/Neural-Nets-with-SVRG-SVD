"""SVRG (Stochastic Variance Reduced Gradient) implementation."""

import tensorflow as tf


class SVRGLoss:
    """
    SVRG loss function for variance-reduced gradient descent.
    
    Computes: L(y, ŷ) = CE(y, ŷ) + snapshot_loss_full - snapshot_loss_batch[i]
    
    This implements the variance reduction technique from:
    "Accelerating Stochastic Gradient Descent using Predictive Variance Reduction"
    (Johnson & Zhang, 2013)
    """
    
    def __init__(self, snapshot_loss_full, snapshot_loss_batch):
        """
        Initialize SVRG loss.
        
        Args:
            snapshot_loss_full: Average loss over full dataset from snapshot model
            snapshot_loss_batch: List of batch losses from snapshot model
        """
        self.counter = 0
        self.snapshot_loss_full = snapshot_loss_full
        self.snapshot_loss_batch = snapshot_loss_batch
    
    def __call__(self, y_true, y_pred):
        """
        Compute SVRG loss with variance reduction.
        
        Args:
            y_true: True labels
            y_pred: Model predictions (logits)
        
        Returns:
            Variance-reduced loss value
        """
        cross_entropy = tf.nn.softmax_cross_entropy_with_logits_v2(
            logits=y_pred, labels=y_true
        )
        variance_correction = (self.snapshot_loss_full - 
                              self.snapshot_loss_batch[self.counter])
        self.counter += 1
        return cross_entropy + variance_correction
    
    def reset_counter(self):
        """Reset batch counter for new epoch."""
        self.counter = 0
