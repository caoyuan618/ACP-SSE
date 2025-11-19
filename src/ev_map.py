import copy
import argparse
import csv
import pandas as pd
import os
import torch
import torchvision
from torchvision import transforms
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from utils.util import *
from loss.hash_loss import *
from dhm.model import *


class CIFAR10WithIndex(torchvision.datasets.CIFAR10):
    def __getitem__(self, idx):
        img, target = super().__getitem__(idx)
        return img, target, idx


def run_eval_map(args):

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
    vgg16hash = VGG16_hash(hash_bits=args.hash_bits)
    vgg16hash.load_state_dict(torch.load(args.model_path, map_location='cpu'))

    criterion = CSQ_Loss(n_class=args.num_classes, hash_bit=args.hash_bits, device=device, lamb=0.1)
    method = 'l1'
    mAP_file = args.map_out
    os.makedirs(os.path.dirname(mAP_file), exist_ok=True)

    df = pd.read_csv(args.result_csv, header=None, names=['group', 'index', 'value'])

    topk = df.nlargest(args.top_k, 'value')
    
    for _, row in topk.iterrows():
        group_num = int(row['group'])
        idx = int(row['index'])
        value = float(row['value'])
        print(group_num)
        print(idx)

        file = f'{args.rates_dir}/{group_num}.csv'

        prune_rates_dicts = get_rate_vgg16(file)
        prune_rates = prune_rates_dicts[idx]
        print(prune_rates)
        prune_model = copy.deepcopy(vgg16hash)
        pruned_model, filters_idx = prune_vgg16(prune_model, method, prune_rates)
        print(pruned_model)

        pruned_model = pruned_model.to(device)

        optimizer = torch.optim.Adam(
            list(pruned_model.parameters()) + list(criterion.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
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

            scheduler.step()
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
    parser = argparse.ArgumentParser(description='Evaluate mAP of top-K pruned models')
    parser.add_argument('--hash_bits', type=int, default=64, help='Hash code length')
    parser.add_argument('--num_classes', type=int, default=10, help='Number of classes (CIFAR-10=10)')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--epochs', type=int, default=150, help='Fine-tuning epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0, help='Weight decay')
    parser.add_argument('--top_k', type=int, default=10, help='Top-K candidates to evaluate')
    parser.add_argument('--model_path', type=str, default='./model/best_vgg16_hash_64bit.pth', help='Pretrained hash model path')
    parser.add_argument('--rates_dir', type=str, default='./rate/vgg16/test', help='Directory of prune rates csv (test split)')
    parser.add_argument('--result_csv', type=str, required=True, help='Path to search results CSV with columns: group,index,value')
    parser.add_argument('--map_out', type=str, default='./result/vgg16/mAP.csv', help='Output CSV for mAP results')
    args = parser.parse_args()
    run_eval_map(args)


