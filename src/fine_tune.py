import copy
import os
import csv
import argparse
from PIL import Image
import torch
import torchvision
from torchvision import transforms
import torch.multiprocessing as mp
from torch.utils.data import Dataset, DataLoader
from utils.util import *
from loss.hash_loss import *
from dhm.model import *


class CIFAR10WithIndex(torchvision.datasets.CIFAR10):
    def __getitem__(self, idx):
        img, target = super().__getitem__(idx)
        return img, target, idx     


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
        return img, torch.tensor(class_idx, dtype=torch.long), idx


def run_fine_tune(args):

    transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616])
    ])

    train_set = CIFAR10WithIndex(root='./data', train=True, download=True, transform=transform)
    test_set = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=2)
    db_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=2)


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resnet50hash = ResNet50_Hash(Bottleneck, hash_bit=args.hash_bits)
    resnet50hash.load_state_dict(torch.load(args.model_path, map_location='cpu'))

    criterion = CSQ_Loss(n_class=args.num_classes, hash_bit=args.hash_bits, device=device, lamb=0.1)

    method = args.method
    mAP_file = args.map_out
    os.makedirs(os.path.dirname(mAP_file), exist_ok=True)

    with open(args.result_txt, 'r') as f:
        content = f.read().strip()

    
    groups = content.split('\n\n')
    all_data = []

    for group_num, group in enumerate(groups, start=1):
        lines = group.strip().splitlines()
        for line in lines:
            parts = line.split()
            if len(parts) < 2:
                continue
            idx = int(parts[0])
            value = float(parts[1])
            all_data.append((group_num, idx, value))


    all_data_sorted = sorted(all_data, key=lambda x: x[2], reverse=True)


    top_k = all_data_sorted[:args.top_k]

    for group_num, idx, value in top_k:
        print(group_num)
        print(idx)

        file = os.path.join(args.rates_dir, f'{group_num}.csv')

        prune_rates_dicts = get_rate_resnet50(file)
        prune_rates = prune_rates_dicts[idx]
        print(prune_rates)
        prune_model = copy.deepcopy(resnet50hash)
        pruned_model, filters_idx = prune_resnet50(prune_model, method, prune_rates)
        print(pruned_model)

        pruned_model = pruned_model.to(device)
        optimizer = torch.optim.Adam(list(pruned_model.parameters()) + list(criterion.parameters()), lr=args.lr)

        # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        for epoch in range(args.epochs):
            pruned_model.train()
            total_loss = 0
            for imgs, labels, indices in train_loader:
                imgs = imgs.to(device)
                labels = labels.to(device)
                indices = indices.to(device)

                outputs = pruned_model(imgs)  # (B, hash_bit)
                loss = criterion(outputs, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * imgs.size(0)

            # scheduler.step()
            avg_loss = total_loss / len(train_loader.dataset)
            print(f'Epoch {epoch + 1}/{args.epochs} | Loss: {avg_loss:.4f}')

        db_code, db_label = compute_hash_codes(db_loader, pruned_model, device)
        test_code, test_label = compute_hash_codes(test_loader, pruned_model, device)
        mAP = calc_map(test_code, db_code, test_label, db_label)
        with open(mAP_file, 'a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([group_num, idx, mAP])


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    parser = argparse.ArgumentParser(description='Lightweight fine-tuning for top-K pruned candidates')
    parser.add_argument('--hash_bits', type=int, default=64, help='Hash code length')
    parser.add_argument('--num_classes', type=int, default=10, help='Number of classes (CIFAR-10=10)')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--epochs', type=int, default=150, help='Fine-tuning epochs')
    parser.add_argument('--lr', type=float, default=1e-5, help='Learning rate')
    parser.add_argument('--model_path', type=str, default='./model/resnet50hash.pth', help='Pretrained hash model path')
    parser.add_argument('--result_txt', type=str, default='./result/resnet50/result.txt', help='Top-K indices result file')
    parser.add_argument('--rates_dir', type=str, default='./rate/resnet50/test', help='Directory containing prune rate csv files')
    parser.add_argument('--map_out', type=str, default='./result/resnet50/mAP.csv', help='Output CSV for mAP results')
    parser.add_argument('--method', type=str, default='l1', help='Pruning method identifier')
    parser.add_argument('--top_k', type=int, default=20, help='How many candidates to fine-tune (from results)')
    args = parser.parse_args()
    run_fine_tune(args)


