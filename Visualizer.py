import matplotlib.pyplot as plt
import os

class TrainingVisualizer:
    def __init__(self):
        self.train_losses = []
        self.val_losses = []
        self.epochs = []
        self.batch_losses = []
    
    def update_batch(self, loss):
        self.batch_losses.append(loss)
    
    def update_epoch(self, epoch, train_loss, val_loss):
        self.epochs.append(epoch)
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        self.plot()
    
    def plot(self):
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        
        # Plot 1 — Epoch losses
        axes[0].plot(self.epochs, self.train_losses, 'b-o', label='Train Loss')
        axes[0].plot(self.epochs, self.val_losses, 'r-o', label='Val Loss')
        axes[0].set_title('Loss per Epoch')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # Plot 2 — Batch losses (smoothed)
        if len(self.batch_losses) > 10:
            # Smooth with rolling average
            window = 50
            smoothed = []
            for i in range(len(self.batch_losses)):
                start = max(0, i - window)
                smoothed.append(sum(self.batch_losses[start:i+1]) / (i - start + 1))
            axes[1].plot(smoothed, 'g-', label='Batch Loss (smoothed)', linewidth=0.8)
            axes[1].set_title('Batch Loss (smoothed)')
            axes[1].set_xlabel('Batch')
            axes[1].set_ylabel('Loss')
            axes[1].legend()
            axes[1].grid(True)
        
        plt.tight_layout()
        # Save instead of blocking execution with plt.show()
        plt.savefig('training_curves_current.png')
        plt.close(fig)
        
        # Print perplexity
        if self.val_losses:
            import math
            perplexity = math.exp(self.val_losses[-1])
            print(f"Latest Val Perplexity: {perplexity:.2f}")