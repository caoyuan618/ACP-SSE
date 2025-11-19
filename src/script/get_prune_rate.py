import os
import csv
import random
from pybloom_live import BloomFilter
import pickle
import numpy as np

def generate_combinations(target_combinations, combinations_per_file, print_interval):

    # layer_channels = [64, 64, 64, 64, 64, 128, 128, 128, 128, 256, 256, 256, 256, 512, 512, 512, 512]
    # layer_channels = [16] + [16] * 18 + [32] * 18 + [64] * 18
    prune_rates = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    layer_channels = [64, 64] + [128, 128] + [256, 256, 256] + [512, 512, 512] + [512, 512, 512] #vgg16
    # layer_channels = (
    #         [64] +
    #         [64, 64, 256] * 3 +  # conv2_x
    #         [128, 128, 512] * 4 +  # conv3_x
    #         [256, 256, 1024] * 6 +  # conv4_x
    #         [512, 512, 2048] * 3  # conv5_x
    # )  # resnet50
    total_channels = sum(layer_channels)

    # Use a Bloom filter to track generated combinations with a 0.1% false-positive rate
    bloom = BloomFilter(capacity=target_combinations, error_rate=0.001)

    file_idx = 1  # file index
    valid_combinations = []
    combination_count = 0
    search_count = 0

    while combination_count < target_combinations:
        combination = []
        combination_tuple = []
        total_pruned_channels = 0

        for layer_index in range(len(layer_channels)):
            prune_rate = random.choice(prune_rates)
            pruned_channels = int(layer_channels[layer_index] * prune_rate)
            combination.append((layer_index, prune_rate))
            combination_tuple.append(prune_rate)
            total_pruned_channels += pruned_channels


        combination_tuple = tuple(combination_tuple)

        search_count += 1
        # Skip if the Bloom filter already contains this combination
        if combination_tuple in bloom:
            continue
        bloom.add(combination_tuple)
        valid_combinations.append(combination)
        combination_count += 1


        if search_count % print_interval == 0:
            print(f"Generated combinations: {combination_count}, Total attempts: {search_count}")

        if len(valid_combinations) >= combinations_per_file:
            save_combinations_to_csv(valid_combinations, file_idx)
            valid_combinations = []
            file_idx += 1


    if valid_combinations:
        save_combinations_to_csv(valid_combinations, file_idx)
 

def save_combinations_to_csv(combinations, idx):
    filename = f"./rate/vgg16/{idx}.csv"
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Layer Index", "Prune Rate"])
        for combination in combinations:
            for layer_index, prune_rate in combination:
                writer.writerow([layer_index, prune_rate])
            writer.writerow([])


def dynamic_expansion(target_combinations, combinations_per_file, print_interval, max_prune_rate_sum=None,
                          checkpoint_file='./rate/vgg16/test/checkpoint.pkl'):

    # layer_channels = [64, 64, 64, 64, 64, 128, 128, 128, 128, 256, 256, 256, 256, 512, 512, 512, 512]
    # layer_channels = [16] + [16] * 18 + [32] * 18 + [64] * 18
    # layer_channels = [64, 64, 64, 64, 64, 64, 64,
    #                   128, 128, 128, 128, 128, 128, 128, 128,
    #                   256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256,
    #                   512, 512, 512, 512, 512, 512]
    layer_channels = [64, 64] + [128, 128] + [256, 256, 256] + [512, 512, 512] + [512, 512, 512]
    # layer_channels = (
    #         [64] +
    #         [64, 64, 256] * 3 +  # conv2_x
    #         [128, 128, 512] * 4 +  # conv3_x
    #         [256, 256, 1024] * 6 +  # conv4_x
    #         [512, 512, 2048] * 3  # conv5_x
    # )
    total_channels = sum(layer_channels)  # total number of channels

    prune_rates = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


    if os.path.exists(checkpoint_file):
        with open(checkpoint_file, 'rb') as f:
            checkpoint = pickle.load(f)
        combination_count = checkpoint['combination_count']
        bloom = checkpoint['bloom']
        file_idx = checkpoint['file_idx']
        valid_combinations = checkpoint['valid_combinations']
        search_count = checkpoint['search_count']
        print("Restored checkpoint, continuing combination generation...")
    else:

        bloom = BloomFilter(capacity=target_combinations, error_rate=0.001)
        combination_count = 0
        valid_combinations = []
        file_idx = 1
        search_count = 0

    while combination_count < target_combinations:
        combination = []
        combination_tuple = []
        total_pruned_channels = 0

        for layer_index in range(len(layer_channels)):
            prune_rate = random.choice(prune_rates)
            pruned_channels = int(layer_channels[layer_index] * prune_rate)
            combination.append((layer_index, prune_rate))
            combination_tuple.append(prune_rate)
            total_pruned_channels += pruned_channels

        # Constrain the overall pruning rate
        total_prune_rate = total_pruned_channels / total_channels
        if total_prune_rate < max_prune_rate_sum:
            continue

        combination_tuple = tuple(combination_tuple)

        search_count += 1
        # Skip if the Bloom filter already contains this combination
        if combination_tuple in bloom:
            continue
        bloom.add(combination_tuple)
        valid_combinations.append(combination)
        combination_count += 1


        if search_count % print_interval == 0:
            print(f"Generated combinations: {combination_count}, total attempts: {search_count}")


        if len(valid_combinations) >= combinations_per_file:
            save_csv(valid_combinations, file_idx)
            valid_combinations = []
            file_idx += 1

        # Persist progress to resume later
        checkpoint = {
            'combination_count': combination_count,
            'bloom': bloom,
            'valid_combinations': valid_combinations,
            'file_idx': file_idx,
            'search_count': search_count
        }
        with open(checkpoint_file, 'wb') as f:
            pickle.dump(checkpoint, f)

    # Save the last batch of combinations
    if valid_combinations:
        save_csv(valid_combinations, file_idx)
    print("Generation complete, total attempts:", search_count)


def save_csv(combinations, idx):
    filename = f"./rate/vgg16/test/{idx}.csv"
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Layer Index", "Prune Rate"])
        for combination in combinations:
            for layer_index, prune_rate in combination:
                writer.writerow([layer_index, prune_rate])
            writer.writerow([])  # separate combinations with a blank row
    print(f"Saved to file: {filename}, combinations in batch: {len(combinations)}")


if __name__ == '__main__':
    os.makedirs("../rate/vgg16", exist_ok=True)
    os.makedirs("../rate/vgg16/test", exist_ok=True)
    # Parameter settings
    target_combinations = 10000  # target number of combinations to generate
    combinations_per_file = 10000  # combinations saved per file
    print_interval = 1000
    generate_combinations(target_combinations, combinations_per_file, print_interval)


