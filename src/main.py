import os
import time
import argparse
import logging
import torch
import torch_geometric
from torch_geometric.loader import DataLoader
from script.dataloader import *
from script.get_prune_rate import *
from dhm.model import *
from utils.util import (
    ContrastiveLoss,
    calculate_l1_norm,
    train_contrastive_model,
    inference_with_similarity,
)
from utils.graph import build_vgg16_graph_structure


def main():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(name)s - %(message)s'
    )
    logger = logging.getLogger(__name__)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f'Using device: {device}')

    parser = argparse.ArgumentParser(description='GCN')
    parser.add_argument('--hidden_dim', type=int, default=128, help='The hidden dim of GCN')
    parser.add_argument('--output_dim', type=int, default=64, help='The output dim of GCN')
    parser.add_argument('--epochs', type=int, default=10, help='Number of contrastive epochs')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate(default: 0.01)')
    parser.add_argument('--top_k', type=int, default=10, help='Top-K candidates to output per file')
    parser.add_argument('--model_path', type=str, default='./model/best_vgg16_hash_64bit.pth', help='Pretrained hash model path')
    parser.add_argument('--rate_dir', type=str, default='./rate/vgg16', help='Directory for rate files')
    parser.add_argument('--result_dir', type=str, default='./result/vgg16', help='Directory for outputs')
    parser.add_argument('--target_combinations', type=int, default=500_000, help='Total prune-rate combinations to generate')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for contrastive training and inference')
    args = parser.parse_args()

    input_dim = 512
    hidden_dim = args.hidden_dim
    output_dim = args.output_dim

    target_length = 512
    vgg16hash = VGG16_hash(hash_bits=64)
    vgg16hash.load_state_dict(torch.load(args.model_path, map_location='cpu'))
    logger.info(f'Loaded pretrained VGG16 hash model from {args.model_path}')
    vgg16hash_G = build_vgg16_graph_structure(vgg16hash)
    l1_norm = calculate_l1_norm(vgg16hash)
    os.makedirs(args.rate_dir, exist_ok=True)
    first_rate_file = os.path.join(args.rate_dir, '1.csv')
    logger.info(f'Loading train data from {first_rate_file}')
    pos_data_list = load_pos_data(first_rate_file, device, vgg16hash_G, l1_norm, target_length)
    neg_data_list = load_neg_data(first_rate_file, device, vgg16hash_G, target_length)
    train_loader_pos = DataLoader(pos_data_list, batch_size=args.batch_size, shuffle=True, collate_fn=torch_geometric.data.Batch.from_data_list)
    train_loader_neg = DataLoader(neg_data_list, batch_size=args.batch_size, shuffle=True, collate_fn=torch_geometric.data.Batch.from_data_list)
    gcn_model = GraphSAGE(input_dim, hidden_dim, output_dim).to(device)

    contrastive_loss = ContrastiveLoss().to(device)
    optimizer = torch.optim.Adam(gcn_model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        logger.info(f'Epoch {epoch + 1} / {args.epochs} - training')
        total_loss = train_contrastive_model(
            gcn_model, train_loader_pos, train_loader_neg, contrastive_loss, optimizer, device
        )
        logger.info(f'Epoch {epoch + 1} contrastive loss: {total_loss:.4f}')


    target_combinations = args.target_combinations
    top_k = args.top_k
    inf_sum_time = 0
    clasim_time_sum = 0
    load_time_sum = 0
    test_dir = os.path.join(args.rate_dir, 'test')
    os.makedirs(test_dir, exist_ok=True)

    logger.info(f'Start dynamic_expansion: target_combinations={target_combinations}')
    expand_start = time.time()
    dynamic_expansion(
        target_combinations, 10000, 1000, max_prune_rate_sum=0.6,
        checkpoint_file=os.path.join(test_dir, 'checkpoint.pkl')
    )
    logger.info(f'dynamic_expansion finished in {time.time() - expand_start:.2f}s, files at {test_dir}')
    original_graph_data = get_ori_data(vgg16hash_G, target_length)
    file_idx = int(target_combinations / 10000)
    os.makedirs(args.result_dir, exist_ok=True)
    result_txt = os.path.join(args.result_dir, 'result.txt')
    logger.info(f'Writing results to {result_txt}')
    for i in range(1, file_idx + 1):
        file = os.path.join(test_dir, f'{i}.csv')
        load_start = time.time()

        test_data = load_test_data(file, device, vgg16hash_G, l1_norm, target_length)
        load_time = time.time() - load_start
        load_time_sum += load_time
        pruned_graph_data = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, collate_fn=torch_geometric.data.Batch.from_data_list)
        # Retrieve the samples most similar to the original model
        top_k_idx, top_k_similarities = inference_with_similarity(
            gcn_model, original_graph_data, pruned_graph_data, device, top_k
        )
        
        with open(result_txt, 'a') as f:
            f.write(f"{i}\n")
            for top_id, top_similarity in zip(top_k_idx, top_k_similarities):
                f.write(f"{top_id}\t{top_similarity}\n")
            f.write('\n')
   

if __name__ == '__main__':
    main()


