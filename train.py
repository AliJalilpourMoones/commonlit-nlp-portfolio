# train.py

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_scheduler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import torch.nn as nn
from tqdm import tqdm
import os

# --- Configuration ---
class Config:
    MODEL_NAME = 'distilbert-base-uncased'
    DATA_DIR = './data/'
    TRAIN_CSV = os.path.join(DATA_DIR, 'summaries_train.csv')
    MAX_LENGTH = 512
    BATCH_SIZE = 8
    LEARNING_RATE = 2e-5
    EPOCHS = 3
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

config = Config()
print(f"Using device: {config.DEVICE}")

# --- Custom PyTorch Dataset ---
class SummaryDataset(Dataset):
    def __init__(self, texts, targets, tokenizer, max_len):
        self.texts = texts
        self.targets = targets
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = str(self.texts[item])
        target = self.targets[item]
        encoding = self.tokenizer.encode_plus(
            text, add_special_tokens=True, max_length=self.max_len,
            return_token_type_ids=False, padding='max_length',
            truncation=True, return_attention_mask=True, return_tensors='pt',
        )
        return {
            'text': text, 'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'targets': torch.tensor(target, dtype=torch.float)
        }

# --- Training and Evaluation Functions ---
def train_epoch(model, data_loader, loss_fn, optimizer, device, scheduler):
    model = model.train()
    total_loss = 0
    for batch in tqdm(data_loader, desc="Training"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        targets = batch["targets"].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = loss_fn(outputs.logits, targets)
        total_loss += loss.item()
        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
    return total_loss / len(data_loader)

def eval_model(model, data_loader, loss_fn, device):
    model = model.eval()
    total_loss = 0
    final_targets, final_outputs = [], []
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["targets"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = loss_fn(outputs.logits, targets)
            total_loss += loss.item()
            final_targets.extend(targets.cpu().detach().numpy().tolist())
            final_outputs.extend(outputs.logits.cpu().detach().numpy().tolist())
    return total_loss / len(data_loader), final_targets, final_outputs

# --- Main Execution Block ---
if __name__ == '__main__':
    print("Loading and preparing data...")
    df = pd.read_csv(config.TRAIN_CSV)
    targets = ['content', 'wording']
    df_train, df_val = train_test_split(df, test_size=0.1, random_state=42)

    print("Initializing tokenizer and datasets...")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    train_dataset = SummaryDataset(df_train.text.to_numpy(), df_train[targets].to_numpy(), tokenizer, config.MAX_LENGTH)
    val_dataset = SummaryDataset(df_val.text.to_numpy(), df_val[targets].to_numpy(), tokenizer, config.MAX_LENGTH)
    train_data_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_data_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE)

    print("Initializing model...")
    model = AutoModelForSequenceClassification.from_pretrained(config.MODEL_NAME, num_labels=len(targets)).to(config.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
    num_training_steps = config.EPOCHS * len(train_data_loader)
    lr_scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps)
    loss_fn = nn.MSELoss()

    best_rmse = float('inf')
    for epoch in range(config.EPOCHS):
        print(f'\nEpoch {epoch + 1}/{config.EPOCHS}')
        train_loss = train_epoch(model, train_data_loader, loss_fn, optimizer, config.DEVICE, lr_scheduler)
        print(f'Training loss: {train_loss:.4f}')
        val_loss, val_targets, val_outputs = eval_model(model, val_data_loader, loss_fn, config.DEVICE)
        print(f'Validation loss: {val_loss:.4f}')
        rmse = mean_squared_error(val_targets, val_outputs, squared=False)
        print(f'Validation RMSE: {rmse:.4f}')
        if rmse < best_rmse:
            print("New best model! Saving...")
            torch.save(model.state_dict(), 'best_model_state.bin')
            best_rmse = rmse

    print(f"\nTraining complete. Best validation RMSE: {best_rmse:.4f}")