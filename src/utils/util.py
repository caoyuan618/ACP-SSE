import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.linalg import hadamard
import torch.nn.functional as F
from sklearn.metrics.pairwise import cosine_similarity  # compute cosine similarity
import time
import random
from . import pruning as _pr
from . import rates as _rates
from . import retrieval as _rt
from . import training as _tr

# Facade re-exports for backward compatibility
calculate_l1_norm = _pr.calculate_l1_norm
model_filters_kept = _pr.model_filters_kept
random_filters_kept = _pr.random_filters_kept
prune_vgg16 = _pr.prune_vgg16
prune_resnet50 = _pr.prune_resnet50
compute_hash_codes = _rt.compute_hash_codes
calc_hamming_dist = _rt.calc_hamming_dist
calc_map = _rt.calc_map
setup_seed = _tr.setup_seed
train_model = _tr.train_model
test_acc_model = _tr.test_acc_model

# Training function
def train(model,fc_layer, train_loader,optimizer_gcn, optimizer_fc, criterion,device):
    model.train()
    fc_layer.train()
    total_loss = 0
    for batch_idx, data in enumerate(train_loader):
        data = data.to(device)
        optimizer_gcn.zero_grad()
        optimizer_fc.zero_grad()
        gcn_out = model(data)
        out = fc_layer(gcn_out).squeeze(dim = 1)
        loss = criterion(out, data.y1)
        loss.backward()
        optimizer_gcn.step()
        optimizer_fc.step()

        total_loss += loss.item()
        print(f"Batch {batch_idx + 1}, Loss: {loss.item():.4f}")
    avg_loss = total_loss / len(train_loader)
    return avg_loss


def prune_resnets(model, method, prune_rates):
    to_replace = []
    bn_adjust = {}  
    filters_kept = {}   
    previous_output_channels = None  

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) and 'shortcut' not in name:
            prune_rate = dict(prune_rates)[name]
            num_filters = module.weight.size(0)
            num_prune = int(num_filters * prune_rate)

            if num_prune >= num_filters:
                num_prune = num_filters - 1
            
            if method == 'random':
                filters_to_prune = torch.randperm(num_filters)[:num_prune]
            elif method == 'l1':
                norms = torch.norm(module.weight.view(num_filters, -1), p=1, dim=1)
                filters_to_prune = torch.argsort(norms)[:num_prune]
           
            mask = torch.ones(num_filters, dtype=torch.bool)
            mask[filters_to_prune] = False
            

            kept_indices = torch.nonzero(mask).squeeze().tolist()
            filters_kept[name] = kept_indices

            in_channels = module.in_channels
            if previous_output_channels is not None:
                in_channels = previous_output_channels

            new_conv = nn.Conv2d(in_channels=in_channels, 
                                 out_channels=num_filters - num_prune,
                                 kernel_size=module.kernel_size, 
                                 stride=module.stride, 
                                 padding=module.padding, 
                                 bias=(module.bias is not None))
            

            new_weight = module.weight[mask, :, :, :].clone()
            if previous_output_channels is not None:
                new_weight = new_weight[:, :previous_output_channels, :, :]

            new_conv.weight = nn.Parameter(new_weight)
            if module.bias is not None:
                new_conv.bias = nn.Parameter(module.bias[mask])
            
            to_replace.append((name, new_conv))
            bn_adjust[name] = mask

            previous_output_channels = num_filters - num_prune

            if 'layer4' in name and 'conv2' in name:
                last_conv_out_channels = previous_output_channels

    for name, new_module in to_replace:
        if name == 'conv1':
            model.conv1 = new_module
            mask = bn_adjust[name]
            new_bn1 = nn.BatchNorm2d(new_module.out_channels)
            new_bn1.weight = nn.Parameter(model.bn1.weight[mask])
            new_bn1.bias = nn.Parameter(model.bn1.bias[mask])
            new_bn1.running_mean = model.bn1.running_mean[mask]
            new_bn1.running_var = model.bn1.running_var[mask]
            model.bn1 = new_bn1
        elif '.' in name:
            parent_name, child_name = name.rsplit('.', 1)
            parent_module = dict(model.named_modules())[parent_name]
            setattr(parent_module, child_name, new_module)

            bn_name = parent_name + '.bn' + child_name[-1]
            if bn_name in dict(model.named_modules()):
                bn_module = dict(model.named_modules())[bn_name]
                new_bn = nn.BatchNorm2d(new_module.out_channels)
                new_bn.weight = nn.Parameter(bn_module.weight[bn_adjust[name]])
                new_bn.bias = nn.Parameter(bn_module.bias[bn_adjust[name]])
                new_bn.running_mean = bn_module.running_mean[bn_adjust[name]]
                new_bn.running_var = bn_module.running_var[bn_adjust[name]]
                setattr(parent_module, 'bn' + child_name[-1], new_bn)


            shortcut_path = parent_name + '.shortcut'
            block_conv_out_channels = parent_module.conv2.out_channels

            new_downsample_seq = nn.Sequential(
                nn.Conv2d(in_channels=parent_module.conv1.in_channels,
                          out_channels=block_conv_out_channels,
                          kernel_size=1,
                          stride=parent_module.conv1.stride,  #
                          bias=False),
                nn.BatchNorm2d(block_conv_out_channels)
            )
            setattr(parent_module, 'shortcut', new_downsample_seq)

            if last_conv_out_channels is not None:
                model.fc = nn.Linear(last_conv_out_channels, model.fc.out_features)

            if last_conv_out_channels is not None:
                model.fc = nn.Linear(last_conv_out_channels, model.fc.out_features)

    return model, filters_kept


class ContrastiveLoss(torch.nn.Module):
    def __init__(self, temperature=0.07):
        super(ContrastiveLoss, self).__init__()
        self.temperature = temperature

    def forward(self, z1, z2, labels):

        batch_size = z1.size(0)

        sim_matrix = torch.matmul(z1, z2.T) / self.temperature
        max_sim = sim_matrix.max(dim=1, keepdim=True)[0]
        sim_matrix_exp = torch.exp(sim_matrix - max_sim)

        row_sum = sim_matrix_exp.sum(dim=1, keepdim=True)
        softmax_matrix = sim_matrix_exp / row_sum

        epsilon = 1e-8
        loss = -torch.log(softmax_matrix.gather(1, labels.view(-1, 1).long()) + epsilon)

        return loss.mean()

# Cosine similarity helper
def calculate_similarity(original_embedding, test_embedding):
    similarity = cosine_similarity(original_embedding.cpu().detach().numpy(), test_embedding.cpu().detach().numpy())
    return similarity


def inference_with_similarity(model, original_graph_data, pruned_graph_data, device, top_k):
    model.eval()


    original_embedding = model(original_graph_data.to(device)).detach()
 
    similarities_with_idx = []
    similarity_time = 0.0  

    
    for batch_test in pruned_graph_data:
        
        pruned_embedding = model(batch_test.to(device)).detach()

        sim_start = time.time()
        similarity = F.cosine_similarity(original_embedding, pruned_embedding, dim=1)
        similarity_time += time.time() - sim_start

        for j in range(similarity.size(0)):
            similarities_with_idx.append((similarity[j], batch_test[j].idx))

    similarities_with_idx.sort(key=lambda x: x[0].item(), reverse=True)

    top_k_ids = [item[1].item() for item in similarities_with_idx[:top_k]]
    top_k_similarities = [item[0].item() for item in similarities_with_idx[:top_k]]

    return top_k_ids, top_k_similarities


def train_contrastive_model(model, train_loader_pos, train_loader_neg, contrastive_loss, optimizer, device):
    model.train()
    running_loss = 0.0

    for batch_pos, batch_neg in zip(train_loader_pos, train_loader_neg):
        optimizer.zero_grad()

        z_pos = model(batch_pos.to(device))
        z_neg = model(batch_neg.to(device))

        labels_pos = torch.ones(z_pos.size(0), device=device)
        labels_neg = torch.zeros(z_neg.size(0), device=device)

        loss_pos = contrastive_loss(z_pos, z_pos, labels_pos)
        loss_neg = contrastive_loss(z_pos, z_neg, labels_neg)

        loss = loss_pos + loss_neg
        loss.backward()
        optimizer.step()

        running_loss += loss_pos.item() + loss_neg.item()

    return running_loss / len(train_loader_pos)


def random_filters_kept(prune_rates, device):
    return _pr.random_filters_kept(prune_rates, device)


def train_model(model, train_loader, test_loader, device, epochs, lr):
    return _tr.train_model(model, train_loader, test_loader, device, epochs, lr)


def test_acc_model(model, test_loader, device):
    return _tr.test_acc_model(model, test_loader, device)


def get_prune_rate(file):
    return _rates.parse_rate_csv("resnet18", file)


def get_rate_res56(file):
    return _rates.parse_rate_csv("resnet56", file)


def final_tune_model(model, train_loader, test_loader, device, epochs, lr):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        scheduler.step()  # adjust learning rate

        train_acc = 100. * correct / total

        # Evaluate on the test set
        model.eval()
        test_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(test_loader):
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                test_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        test_acc = 100. * correct / total

        print('Epoch: %d, Train Loss: %.3f, Train Acc: %.3f%%, Test Acc: %.3f%%' %
              (epoch + 1, train_loss / len(train_loader), train_acc, test_acc))

        if test_acc > best_acc:
            best_acc = test_acc
    print("Best Test Accuracy: {:.3f}%".format(best_acc))
    model.accuracy = test_acc_model(model,test_loader,device)
    return model


def get_rate_vgg16(file):
    return _rates.parse_rate_csv("vgg16", file)


def prune_vgg16(model, method, prune_rates):
    return _pr.prune_vgg16(model, method, prune_rates)


def get_rate_resnet34(file):
    return _rates.parse_rate_csv("resnet34", file)


def get_rate_resnet50(file):
    return _rates.parse_rate_csv("resnet50", file)


def prune_resnet50(model, method, prune_rates):
    return _pr.prune_resnet50(model, method, prune_rates)


def compute_hash_codes(dataloader, model, device):
    return _rt.compute_hash_codes(dataloader, model, device)


def calc_hamming_dist(B1, B2):
    return _rt.calc_hamming_dist(B1, B2)


def calc_map(qB, rB, query_label, retrieval_label, k=None):
    return _rt.calc_map(qB, rB, query_label, retrieval_label, k)


def setup_seed(seed):
    return _tr.setup_seed(seed)


