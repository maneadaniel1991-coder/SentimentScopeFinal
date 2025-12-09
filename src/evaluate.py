import torch
from sklearn.metrics import classification_report, confusion_matrix

from .config import Config
from .data import create_dataloaders
from .model import SentimentClassifier


def calculate_accuracy(model, data_loader, device):
    """
    Calculate accuracy of a binary classifier over a full DataLoader.
    Returns accuracy in percent.
    """
    model.eval()
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # Forward pass
            outputs = model(input_ids=input_ids,
                            attention_mask=attention_mask)

            # Handle both HuggingFace-style outputs and plain logits
            logits = outputs.logits if hasattr(outputs, "logits") else outputs

            # For binary classification with 2 logits per sample
            preds = torch.argmax(logits, dim=1)

            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)

    accuracy = (total_correct / total_samples) * 100.0
    return accuracy


@torch.no_grad()
def evaluate_on_test(cfg: Config, max_batches: int | None = None):
    """
    Evaluate the best saved model on the IMDB test set.

    If max_batches is provided, only the first N batches are evaluated.
    For the final project report, call this WITHOUT max_batches.
    """
    _, _, test_loader = create_dataloaders(cfg)

    model = SentimentClassifier(cfg).to(cfg.device)
    model.load_state_dict(torch.load("best_model.pt", map_location=cfg.device))
    model.eval()

    all_labels = []
    all_preds = []

    for i, batch in enumerate(test_loader):
        input_ids = batch["input_ids"].to(cfg.device)
        attention_mask = batch["attention_mask"].to(cfg.device)
        labels = batch["labels"].to(cfg.device)

        outputs = model(input_ids=input_ids,
                        attention_mask=attention_mask)

        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        preds = torch.argmax(logits, dim=1)

        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())

        if max_batches is not None and (i + 1) >= max_batches:
            break

    report = classification_report(all_labels, all_preds, output_dict=True)
    cm = confusion_matrix(all_labels, all_preds)

    # Also compute simple overall accuracy
    correct = sum(int(p == l) for p, l in zip(all_preds, all_labels))
    accuracy = 100.0 * correct / len(all_labels)

    return {
        "report": report,
        "confusion_matrix": cm,
        "accuracy": accuracy,
    }
