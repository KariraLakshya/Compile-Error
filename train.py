import torch
import matplotlib.pyplot as plt
from Visualizer import TrainingVisualizer

def train(model, train_loader, val_loader, optimizer, scheduler, device, epochs=20):
    best_val_loss = float('inf')
    patience = 3
    patience_counter = 0
    viz = TrainingVisualizer()  # Add visualizer
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        
        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            train_loss += loss.item()
            viz.update_batch(loss.item())  # Track batch loss
            
            if batch_idx % 100 == 0:
                print(f"Epoch {epoch+1} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                _, loss = model(x, y)
                val_loss += loss.item()
        
        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)
        
        # Update plots after every epoch
        viz.update_epoch(epoch + 1, avg_train, avg_val)
        print(f"\nEpoch {epoch+1} | Train: {avg_train:.4f} | Val: {avg_val:.4f}\n")
        
        # Save best model
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
            torch.save(model.state_dict(), 'best_model.pt')
            print(f"✓ Best model saved — Val loss: {best_val_loss:.4f}")
        else:
            patience_counter += 1
            print(f"No improvement — patience {patience_counter}/{patience}")
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Final plot save
    plt.savefig('training_curves.png')
    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    return viz