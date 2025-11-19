from typing import Dict, List


def parse_rate_csv(model_family: str, file: str) -> List[Dict[str, float]]:
    if model_family.lower() == "vgg16":
        layer_names = [
            "block1.conv1", "block1.conv2",
            "block2.conv1", "block2.conv2",
            "block3.conv1", "block3.conv2", "block3.conv3",
            "block4.conv1", "block4.conv2", "block4.conv3",
            "block5.conv1", "block5.conv2", "block5.conv3",
        ]
    elif model_family.lower() == "resnet56":
        layer_names = ['conv1']
        for i in range(9):
            layer_names.append(f'layer1.{i}.conv1')
            layer_names.append(f'layer1.{i}.conv2')
        for i in range(9):
            layer_names.append(f'layer2.{i}.conv1')
            layer_names.append(f'layer2.{i}.conv2')
        for i in range(9):
            layer_names.append(f'layer3.{i}.conv1')
            layer_names.append(f'layer3.{i}.conv2')
    elif model_family.lower() == "resnet50":
        layer_names = ['conv1']
        block_counts = {'layer1': 3, 'layer2': 4, 'layer3': 6, 'layer4': 3}
        for layer_name, num_blocks in block_counts.items():
            for block_idx in range(num_blocks):
                layer_names.append(f"{layer_name}.{block_idx}.conv1")
                layer_names.append(f"{layer_name}.{block_idx}.conv2")
                layer_names.append(f"{layer_name}.{block_idx}.conv3")
    elif model_family.lower() == "resnet34":
        layer_names = ['conv1']
        block_counts = {'layer1': 3, 'layer2': 4, 'layer3': 6, 'layer4': 3}
        for layer_name, num_blocks in block_counts.items():
            for block_idx in range(num_blocks):
                layer_names.append(f"{layer_name}.{block_idx}.conv1")
                layer_names.append(f"{layer_name}.{block_idx}.conv2")
    elif model_family.lower() == "resnet18":
        layer_names = ['conv1']
        block_counts = {'layer1': 2, 'layer2': 2, 'layer3': 2, 'layer4': 2}
        for layer_name, num_blocks in block_counts.items():
            for block_idx in range(num_blocks):
                layer_names.append(f"{layer_name}.{block_idx}.conv1")
                layer_names.append(f"{layer_name}.{block_idx}.conv2")
    else:
        raise ValueError(f"Unsupported model_family: {model_family}")

    prune_rate_dicts: List[Dict[str, float]] = []
    with open(file, 'r') as f:
        next(f)  # skip header
        current_dict: Dict[str, float] = {}
        for line in f:
            line = line.strip()
            if not line:
                if current_dict:
                    prune_rate_dicts.append(current_dict)
                    current_dict = {}
                continue
            parts = line.split(',')
            if len(parts) == 2:
                idx, value = parts
                idx_i = int(idx)
                val_f = float(value)
                if idx_i < len(layer_names):
                    layer_name = layer_names[idx_i]
                    current_dict[layer_name] = val_f
                else:
                    # out-of-range index; ignore
                    pass
        if current_dict:
            prune_rate_dicts.append(current_dict)
    return prune_rate_dicts


