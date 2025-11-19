import os

from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from dhm.model import *
from loss.hash_loss import *
from utils.util import *
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.models as models

class ImageNet100TxtDataset(Dataset):
    def __init__(self, list_file, img_root, transform=None):
        with open(list_file, 'r') as f:
            self.lines = [line.strip() for line in f if line.strip()]
        self.img_root = img_root
        self.transform = transform

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, idx):
        parts = self.lines[idx].split()
    
        rel_path = parts[0]
        label_vals = list(map(int, parts[1:]))
        class_idx = label_vals.index(1)
        
        img_path = os.path.join(self.img_root, rel_path)
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        label = torch.tensor(label_vals, dtype=torch.float32)
        return img, label, idx


def main():
    hash_bit = 64
    num_classes = 10
    batch_size = 128
    epochs = 150
    lr = 1e-3
    weight_decay = 1e-5

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)


    transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616])
    ])

    train_set = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    test_set = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=2)
    db_loader = DataLoader(train_set, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=2)

   
    model = VGG16_hash(hash_bits=hash_bit).to(device)
    criterion = CSQ_Loss(n_class=num_classes, hash_bit=hash_bit, device=device, lamb=0.1)
    optimizer = torch.optim.Adam(list(model.parameters()) + list(criterion.parameters()), lr=lr,
                                 weight_decay=weight_decay)
   
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for img, label, indices in train_loader:
            img, label = img.to(device), label.to(device)
            out = model(img)
            loss = criterion(out, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * img.size(0)
        avg_loss = total_loss / len(train_loader.dataset)
        print(f'Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}')

    os.makedirs('./model',exist_ok=True)

    torch.save(model.state_dict(), f'./model/vgg16hash_64bit.pth')

    print("Generating hash codes...")
    db_code, db_label = compute_hash_codes(db_loader, model, device)
    test_code, test_label = compute_hash_codes(test_loader, model, device)
    mAP = calc_map(test_code,  db_code, test_label, db_label)
    print(f"mAP@all: {mAP:.4f}")


if __name__ == '__main__':
    main()


