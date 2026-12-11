import argparse

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

CROP = (180, 130, 480, 430)   # left, top, right, bottom: a box around the cone
CLASSES = ["jet", "no_jet"]

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=0)
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--holdout", type=float, default=0)
args = parser.parse_args()

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

df = pd.read_csv("results/labels.csv", low_memory=False)
tag = ""
if args.holdout:
    df["split"] = "train"
    df.loc[df["voltage_kV"] == args.holdout, "split"] = "test"
    tag = f"_holdout_{args.holdout}kV"
    print("holding out", args.holdout, "kV")
train_df = df[df["split"] == "train"]
test_df = df[df["split"] == "test"]
if args.limit:
    train_df = train_df.sample(min(args.limit, len(train_df)), random_state=0)
    test_df = test_df.sample(min(args.limit, len(test_df)), random_state=0)
print("train frames:", len(train_df), " test frames:", len(test_df))


class FrameDataset(Dataset):
    def __init__(self, table, train):
        self.table = table.reset_index(drop=True)
        steps = [transforms.Resize((224, 224))]
        if train:
            steps.append(transforms.RandomHorizontalFlip())
        steps.append(transforms.ToTensor())
        steps.append(transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
        self.transform = transforms.Compose(steps)

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        row = self.table.iloc[i]
        img = Image.open(row["path"]).convert("RGB").crop(CROP)
        return self.transform(img), CLASSES.index(row["label"])


train_loader = DataLoader(FrameDataset(train_df, True), batch_size=64, shuffle=True, num_workers=4, multiprocessing_context="fork")
test_loader = DataLoader(FrameDataset(test_df, False), batch_size=64, shuffle=False, num_workers=4, multiprocessing_context="fork")

model = models.resnet18(weights="DEFAULT")
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model = model.to(device)

counts = train_df["label"].value_counts()
weights = torch.tensor([len(train_df) / (len(CLASSES) * counts.get(c, 1)) for c in CLASSES], dtype=torch.float32)
loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)


def run_test():
    model.eval()
    total_loss, probs = 0.0, []
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            out = model(images)
            total_loss += loss_fn(out, labels).item() * len(labels)
            probs.append(torch.softmax(out, dim=1).cpu())
    return total_loss / len(test_df), torch.cat(probs)


log = []
for epoch in range(1, args.epochs + 1):
    model.train()
    total_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
    train_loss = total_loss / len(train_df)
    test_loss, probs = run_test()
    pred = [CLASSES[i] for i in probs.argmax(dim=1)]
    accuracy = float((pd.Series(pred).values == test_df["label"].values).mean())
    log.append({"epoch": epoch, "train_loss": train_loss, "test_loss": test_loss, "test_accuracy": accuracy})
    print(log[-1])

pd.DataFrame(log).to_csv(f"results/training_log{tag}.csv", index=False)

out = test_df[["path", "video", "voltage_kV", "t_s", "label"]].copy()
out["predicted"] = pred
out["p_no_jet"] = probs[:, CLASSES.index("no_jet")].numpy()
out.to_csv(f"results/test_predictions{tag}.csv", index=False)
if not tag:
    torch.save(model.state_dict(), "results/model.pt")
print("saved results for", tag if tag else "the fixed split")
