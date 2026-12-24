import torch


def train_one_epoch(model, loader, optimizer, criterion):
    """Train for one pass over the data and return the average loss."""
    model.train()
    total_loss = 0.0
    seen = 0
    for images, labels in loader:
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        seen += labels.size(0)
    return total_loss / seen


@torch.no_grad()
def accuracy(model, loader):
    """Return the share of correct predictions, from 0 to 1."""
    model.eval()
    correct = 0
    seen = 0
    for images, labels in loader:
        correct += (model(images).argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)
    return correct / seen
