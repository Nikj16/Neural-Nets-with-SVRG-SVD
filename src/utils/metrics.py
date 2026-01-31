"""Variance calculation and tracking utilities."""

import numpy as np


class VarianceTracker:
    """Tracks and computes gradient variance during training."""
    
    def __init__(self, output_file=None):
        """
        Initialize variance tracker.
        
        Args:
            output_file: Optional file path to save variance values
        """
        self.batch_variances = []
        self.epoch_variances = []
        self.output_file = output_file
        self.file_handle = None
        
        if output_file:
            self.file_handle = open(output_file, 'w')
    
    def compute_variance(self, losses):
        """
        Compute cumulative variance of losses.
        
        Args:
            losses: List of loss values
            
        Returns:
            List of variance values at each step
        """
        variances = []
        for i in range(1, len(losses)):
            subset = losses[:i]
            mean = sum(subset) / len(subset)
            var = sum([(loss - mean)**2 for loss in subset]) / len(subset)
            variances.append(var)
            
            if self.file_handle:
                self.file_handle.write(f'{var}\n')
        
        return variances
    
    def record_epoch_variance(self, losses):
        """
        Record variance at epoch end.
        
        Args:
            losses: List of batch losses for the epoch
            
        Returns:
            Final variance value for the epoch
        """
        if len(losses) > 1:
            variances = self.compute_variance(losses)
            final_var = variances[-1]
            self.epoch_variances.append(final_var)
            return final_var
        return 0.0
    
    def close(self):
        """Close output file if open."""
        if self.file_handle:
            self.file_handle.close()
