import torch
import torch.nn as nn
from typing import Dict, List, Tuple


def calculate_l1_norm(model: nn.Module) -> Dict[str, torch.Tensor]:
    l1_norms: Dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) and 'shortcut' not in name:
            norms = torch.norm(module.weight.view(module.weight.size(0), -1), p=1, dim=1)
            l1_norms[name] = norms
    return l1_norms


def model_filters_kept(l1_norms: Dict[str, torch.Tensor], prune_rates: Dict[str, float], device: torch.device) -> Dict[str, List[int]]:
    filters_kept: Dict[str, List[int]] = {}
    for name, norms in l1_norms.items():
        prune_rate = dict(prune_rates).get(name, 0)
        num_filters = norms.size(0)
        num_prune = int(num_filters * prune_rate)
        if num_prune >= num_filters:
            num_prune = num_filters - 1
        norms = norms.to(device)
        filters_to_prune = torch.topk(norms, num_prune, largest=False).indices
        mask = torch.ones(num_filters, dtype=torch.bool, device=device)
        mask.scatter_(0, filters_to_prune, False)
        kept_indices = torch.nonzero(mask).squeeze().tolist()
        filters_kept[name] = kept_indices
    return filters_kept


def random_filters_kept(prune_rates: Dict[str, float], device: torch.device):
    filters_kept = {}
    for name, rate in prune_rates.items():
        if isinstance(rate, float):
            # placeholder tensor length 1; real pipeline supplies norms to derive length
            norms = torch.tensor([rate], device=device)
        elif isinstance(rate, torch.Tensor):
            norms = rate
        else:
            raise TypeError(f"Unsupported prune rate type for {name}: {type(rate)}")
        num_filters = norms.size(0)
        num_prune = int(num_filters * rate) if isinstance(rate, float) else 0
        if num_prune >= num_filters:
            num_prune = num_filters - 1
        indices = torch.randperm(num_filters, device=device)
        filters_to_prune = indices[:num_prune]
        mask = torch.ones(num_filters, dtype=torch.bool, device=device)
        mask.scatter_(0, filters_to_prune, False)
        kept_indices = torch.nonzero(mask).squeeze().tolist()
        filters_kept[name] = kept_indices
    return filters_kept


def prune_vgg16(model: nn.Module, method: str, prune_rates: Dict[str, float]):
    to_replace = []
    bn_adjust = {}
    filters_kept = {}
    previous_output_channels = None
    last_conv_out_channels = None
    block_names = ["block1", "block2", "block3", "block4", "block5"]
    for block_name in block_names:
        block = getattr(model, block_name)
        for child_key, module in block.named_children():
            if isinstance(module, nn.Conv2d):
                conv_full_name = f"{block_name}.{child_key}"
                if conv_full_name not in prune_rates:
                    continue
                prune_rate = prune_rates[conv_full_name]
                num_filters = module.weight.size(0)
                num_prune = int(num_filters * prune_rate)
                if num_prune >= num_filters:
                    num_prune = num_filters - 1
                if method == 'random':
                    filters_to_prune = torch.randperm(num_filters)[:num_prune]
                elif method == 'l1':
                    norms = torch.norm(module.weight.view(num_filters, -1), p=1, dim=1)
                    filters_to_prune = torch.argsort(norms)[:num_prune]
                else:
                    raise ValueError("Unsupported method. Use 'random' or 'l1'.")
                mask = torch.ones(num_filters, dtype=torch.bool)
                mask[filters_to_prune] = False
                kept_indices = torch.nonzero(mask).squeeze().tolist()
                filters_kept[conv_full_name] = kept_indices
                in_channels = module.in_channels if (previous_output_channels is None) else previous_output_channels
                new_out_channels = num_filters - num_prune
                new_conv = nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=new_out_channels,
                    kernel_size=module.kernel_size,
                    stride=module.stride,
                    padding=module.padding,
                    dilation=module.dilation,
                    groups=module.groups,
                    bias=(module.bias is not None)
                )
                new_weight = module.weight[mask, :, :, :].clone()
                if previous_output_channels is not None:
                    new_weight = new_weight[:, :previous_output_channels, :, :]
                new_conv.weight = nn.Parameter(new_weight)
                if module.bias is not None:
                    new_conv.bias = nn.Parameter(module.bias[mask].clone())
                to_replace.append((block_name, child_key, conv_full_name, new_conv))
                bn_adjust[conv_full_name] = mask
                previous_output_channels = new_out_channels
                last_conv_out_channels = new_out_channels
    for block_name, child_key, conv_full_name, new_conv in to_replace:
        block = getattr(model, block_name)
        block._modules[child_key] = new_conv
        suffix = child_key.replace("conv", "")
        bn_name = f"bn{suffix}"
        if bn_name in block._modules and isinstance(block._modules[bn_name], nn.BatchNorm2d):
            old_bn = block._modules[bn_name]
            new_bn = nn.BatchNorm2d(new_conv.out_channels)
            mask = bn_adjust[conv_full_name]
            new_bn.weight = nn.Parameter(old_bn.weight[mask].clone())
            new_bn.bias = nn.Parameter(old_bn.bias[mask].clone())
            new_bn.running_mean = old_bn.running_mean[mask].clone()
            new_bn.running_var = old_bn.running_var[mask].clone()
            block._modules[bn_name] = new_bn
    if last_conv_out_channels is not None and hasattr(model, "classifier"):
        old_linear = model.classifier[1]
        model.classifier[1] = nn.Linear(last_conv_out_channels, old_linear.out_features)
    return model, filters_kept


def prune_resnet50(model: nn.Module, method: str, prune_rates: Dict[str, float]):
    filters_kept = {}
    conv1 = model.conv1
    rate = prune_rates.get("conv1", 0.0)
    num_filters = conv1.weight.size(0)
    num_prune = int(num_filters * rate)
    if num_prune >= num_filters:
        num_prune = num_filters - 1
    if method == "random":
        filt_to_prune = torch.randperm(num_filters)[:num_prune]
    elif method == "l1":
        norms = torch.norm(conv1.weight.view(num_filters, -1), p=1, dim=1)
        filt_to_prune = torch.argsort(norms)[:num_prune]
    else:
        raise ValueError("Unsupported pruning method")
    mask = torch.ones(num_filters, dtype=torch.bool)
    mask[filt_to_prune] = False
    kept = torch.nonzero(mask).squeeze().tolist()
    if isinstance(kept, int):
        kept = [kept]
    filters_kept["conv1"] = kept
    new_out_channels = num_filters - num_prune
    new_conv1 = nn.Conv2d(conv1.in_channels, new_out_channels,
                          kernel_size=conv1.kernel_size, stride=conv1.stride,
                          padding=conv1.padding, bias=(conv1.bias is not None))
    new_conv1.weight = nn.Parameter(conv1.weight[mask].clone())
    if conv1.bias is not None:
        new_conv1.bias = nn.Parameter(conv1.bias[mask].clone())
    model.conv1 = new_conv1
    bn1 = model.bn1
    new_bn1 = nn.BatchNorm2d(new_out_channels)
    new_bn1.weight = nn.Parameter(bn1.weight[mask].clone())
    new_bn1.bias = nn.Parameter(bn1.bias[mask].clone())
    new_bn1.running_mean = bn1.running_mean[mask].clone()
    new_bn1.running_var = bn1.running_var[mask].clone()
    model.bn1 = new_bn1
    global_in_channels = new_out_channels
    for layer_name in ["layer1", "layer2", "layer3", "layer4"]:
        layer = getattr(model, layer_name)
        for b_idx, block in enumerate(layer):
            prefix = f"{layer_name}.{b_idx}."
            block_in_channels = global_in_channels
            conv_name = prefix + "conv1"
            rate = prune_rates.get(conv_name, 0.0)
            num_filters = block.conv1.weight.size(0)
            num_prune = int(num_filters * rate)
            if num_prune >= num_filters:
                num_prune = num_filters - 1
            if method == "random":
                filt_to_prune = torch.randperm(num_filters)[:num_prune]
            elif method == "l1":
                norms = torch.norm(block.conv1.weight.view(num_filters, -1), p=1, dim=1)
                filt_to_prune = torch.argsort(norms)[:num_prune]
            mask = torch.ones(num_filters, dtype=torch.bool)
            mask[filt_to_prune] = False
            kept = torch.nonzero(mask).squeeze().tolist()
            if isinstance(kept, int):
                kept = [kept]
            filters_kept[conv_name] = kept
            new_out_conv1 = num_filters - num_prune
            new_conv1_blk = nn.Conv2d(block_in_channels, new_out_conv1,
                                      kernel_size=block.conv1.kernel_size,
                                      stride=block.conv1.stride,
                                      padding=block.conv1.padding,
                                      bias=(block.conv1.bias is not None))
            new_conv1_blk.weight = nn.Parameter(block.conv1.weight[mask, :block_in_channels, :, :].clone())
            if block.conv1.bias is not None:
                new_conv1_blk.bias = nn.Parameter(block.conv1.bias[mask].clone())
            block.conv1 = new_conv1_blk
            new_bn1_blk = nn.BatchNorm2d(new_out_conv1)
            new_bn1_blk.weight = nn.Parameter(block.bn1.weight[mask].clone())
            new_bn1_blk.bias = nn.Parameter(block.bn1.bias[mask].clone())
            new_bn1_blk.running_mean = block.bn1.running_mean[mask].clone()
            new_bn1_blk.running_var = block.bn1.running_var[mask].clone()
            block.bn1 = new_bn1_blk
            conv_name = prefix + "conv2"
            rate = prune_rates.get(conv_name, 0.0)
            num_filters = block.conv2.weight.size(0)
            num_prune = int(num_filters * rate)
            if num_prune >= num_filters:
                num_prune = num_filters - 1
            if method == "random":
                filt_to_prune = torch.randperm(num_filters)[:num_prune]
            elif method == "l1":
                norms = torch.norm(block.conv2.weight.view(num_filters, -1), p=1, dim=1)
                filt_to_prune = torch.argsort(norms)[:num_prune]
            mask = torch.ones(num_filters, dtype=torch.bool)
            mask[filt_to_prune] = False
            kept = torch.nonzero(mask).squeeze().tolist()
            if isinstance(kept, int):
                kept = [kept]
            filters_kept[conv_name] = kept
            new_out_conv2 = num_filters - num_prune
            new_conv2_blk = nn.Conv2d(new_out_conv1, new_out_conv2,
                                      kernel_size=block.conv2.kernel_size,
                                      stride=block.conv2.stride,
                                      padding=block.conv2.padding,
                                      bias=(block.conv2.bias is not None))
            new_conv2_blk.weight = nn.Parameter(block.conv2.weight[mask, :new_out_conv1, :, :].clone())
            if block.conv2.bias is not None:
                new_conv2_blk.bias = nn.Parameter(block.conv2.bias[mask].clone())
            block.conv2 = new_conv2_blk
            new_bn2_blk = nn.BatchNorm2d(new_out_conv2)
            new_bn2_blk.weight = nn.Parameter(block.bn2.weight[mask].clone())
            new_bn2_blk.bias = nn.Parameter(block.bn2.bias[mask].clone())
            new_bn2_blk.running_mean = block.bn2.running_mean[mask].clone()
            new_bn2_blk.running_var = block.bn2.running_var[mask].clone()
            block.bn2 = new_bn2_blk
            conv_name = prefix + "conv3"
            rate = prune_rates.get(conv_name, 0.0)
            num_filters = block.conv3.weight.size(0)
            num_prune = int(num_filters * rate)
            if num_prune >= num_filters:
                num_prune = num_filters - 1
            if method == "random":
                filt_to_prune = torch.randperm(num_filters)[:num_prune]
            elif method == "l1":
                norms = torch.norm(block.conv3.weight.view(num_filters, -1), p=1, dim=1)
                filt_to_prune = torch.argsort(norms)[:num_prune]
            mask = torch.ones(num_filters, dtype=torch.bool)
            mask[filt_to_prune] = False
            kept = torch.nonzero(mask).squeeze().tolist()
            if isinstance(kept, int):
                kept = [kept]
            filters_kept[conv_name] = kept
            new_out_conv3 = num_filters - num_prune
            new_conv3_blk = nn.Conv2d(new_out_conv2, new_out_conv3,
                                      kernel_size=block.conv3.kernel_size,
                                      stride=block.conv3.stride,
                                      padding=block.conv3.padding,
                                      bias=(block.conv3.bias is not None))
            new_conv3_blk.weight = nn.Parameter(block.conv3.weight[mask, :new_out_conv2, :, :].clone())
            if block.conv3.bias is not None:
                new_conv3_blk.bias = nn.Parameter(block.conv3.bias[mask].clone())
            block.conv3 = new_conv3_blk
            new_bn3_blk = nn.BatchNorm2d(new_out_conv3)
            new_bn3_blk.weight = nn.Parameter(block.bn3.weight[mask].clone())
            new_bn3_blk.bias = nn.Parameter(block.bn3.bias[mask].clone())
            new_bn3_blk.running_mean = block.bn3.running_mean[mask].clone()
            new_bn3_blk.running_var = block.bn3.running_var[mask].clone()
            block.bn3 = new_bn3_blk
            if hasattr(block, "shortcut") and len(block.shortcut) > 0:
                shortcut_conv = block.shortcut[0]
                new_shortcut = nn.Sequential(
                    nn.Conv2d(block_in_channels, new_out_conv3, kernel_size=1,
                              stride=shortcut_conv.stride, bias=False),
                    nn.BatchNorm2d(new_out_conv3)
                )
                block.shortcut = new_shortcut
            else:
                if block_in_channels != new_out_conv3:
                    block.shortcut = nn.Sequential(
                        nn.Conv2d(block_in_channels, new_out_conv3, kernel_size=1,
                                  stride=1, bias=False),
                        nn.BatchNorm2d(new_out_conv3)
                    )
            global_in_channels = new_out_conv3
    if hasattr(model, "fc"):
        model.fc = nn.Linear(global_in_channels, model.fc.out_features)
    return model, filters_kept


