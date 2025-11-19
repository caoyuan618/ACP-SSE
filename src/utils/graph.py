import networkx as nx
from torch_geometric.data import Data
from collections import defaultdict
from utils.util import *


def build_resnet18_graph_structure(model):
    G = nx.DiGraph()
    layer_id = 0
    layer_mapping = {}
    skip_connections = defaultdict(list)


    def add_node(name, layer):
        nonlocal layer_id
        G.add_node(layer_id, name=name)
        layer_mapping[name] = layer_id
        layer_id += 1


    add_node('conv1', model.conv1)
    add_node('bn1', model.bn1)
    add_node('maxpool', model.maxpool)

    current_node = layer_mapping['conv1']
    G.add_edge(current_node, layer_mapping['bn1'])
    current_node = layer_mapping['bn1']
    G.add_edge(current_node, layer_mapping['maxpool'])
    current_node = layer_mapping['maxpool']


    for layer_name in ['layer1', 'layer2', 'layer3', 'layer4']:
        layer = getattr(model, layer_name)
        for block_idx, block in enumerate(layer):
            block_prefix = f"{layer_name}.{block_idx}"
            conv1 = f"{block_prefix}.conv1"
            bn1 = f"{block_prefix}.bn1"
            conv2 = f"{block_prefix}.conv2"
            bn2 = f"{block_prefix}.bn2"


            add_node(conv1, block.conv1)
            add_node(bn1, block.bn1)
            add_node(conv2, block.conv2)
            add_node(bn2, block.bn2)

            G.add_edge(current_node, layer_mapping[conv1])
            G.add_edge(layer_mapping[conv1], layer_mapping[bn1])
            G.add_edge(layer_mapping[bn1], layer_mapping[conv2])
            G.add_edge(layer_mapping[conv2], layer_mapping[bn2])

            skip_connections[layer_mapping[bn2]].append(current_node)


            current_node = layer_mapping[bn2]


    add_node('avgpool', model.avgpool)
    add_node('fc', model.fc)

    G.add_edge(current_node, layer_mapping['avgpool'])
    G.add_edge(layer_mapping['avgpool'], layer_mapping['fc'])

    # 添加残差连接
    for target, sources in skip_connections.items():
        for source in sources:
            G.add_edge(source, target)

    # 返回图结构
    return G


def build_graph(G, target_length, layer_feature_dict):

    features = []
    previous_conv_feature = [0] * target_length
    for node_id, node_data in G.nodes(data=True):
        name = node_data['name']

        feature = [-1] * target_length

        if name in layer_feature_dict:

            indices = layer_feature_dict[name]
            if isinstance(indices, int):
                indices = [indices]
            for idx in indices:
                if idx < target_length:
                    feature[idx] = 1
            previous_conv_feature = feature
        elif 'bn' in name:
            feature = previous_conv_feature
        elif 'maxpool' in name:
            feature = previous_conv_feature
        elif 'fc' in name:
            feature = [1] * target_length
    
        features.append(feature)

    features = torch.tensor(features, dtype=torch.float)

    edge_index = []
    for edge in G.edges():
        edge_index.append([edge[0], edge[1]])
    

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    
    # 创建图数据对象
    data = Data(x=features, edge_index=edge_index)
    
    return data


def build_graph_ori(G, target_length, layer_feature_dict):
    if layer_feature_dict is None:
        layer_feature_dict = {}

    features = []
    previous_conv_feature = [0] * target_length


    is_empty = len(layer_feature_dict) == 0

    for node_id, node_data in G.nodes(data=True):
        name = node_data['name']

        feature = [-1] * target_length

        if is_empty:
            feature = [1] * target_length

        elif name in layer_feature_dict:
            indices = layer_feature_dict[name]
            for idx in indices:
                if idx < target_length:
                    feature[idx] = 1  # 将指定索引位置的值置为1
            previous_conv_feature = feature  # 更新上一个卷积层的特征
        elif 'bn' in name:

            feature = previous_conv_feature
        elif 'maxpool' in name:
            feature = previous_conv_feature
        elif 'fc' in name:

            feature = [1] * target_length
        elif 'classifier' in name:
            feature = [1] * target_length
        features.append(feature)


    features = torch.tensor(features, dtype=torch.float)

    edge_index = []
    for edge in G.edges():
        edge_index.append([edge[0], edge[1]])  # 边的起点和终点


    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

    # 创建图数据对象
    data = Data(x=features, edge_index=edge_index)

    return data


def build_resnet56_graph_structure(model):
    G = nx.DiGraph()
    layer_id = 0
    layer_mapping = {}
    skip_connections = defaultdict(list)


    def add_node(name, layer):
        nonlocal layer_id
        G.add_node(layer_id, name=name)
        layer_mapping[name] = layer_id
        layer_id += 1

    # 添加初始层
    add_node('conv1', model.conv1)
    add_node('bn1', model.bn1)

    # 建立初始层之间的连接
    current_node = layer_mapping['conv1']
    G.add_edge(current_node, layer_mapping['bn1'])
    current_node = layer_mapping['bn1']


    # 处理每个layer中的BasicBlock
    for layer_name in ['layer1', 'layer2', 'layer3']:
        layer = getattr(model, layer_name)
        for block_idx, block in enumerate(layer):
            block_prefix = f"{layer_name}.{block_idx}"
            conv1 = f"{block_prefix}.conv1"
            bn1 = f"{block_prefix}.bn1"
            conv2 = f"{block_prefix}.conv2"
            bn2 = f"{block_prefix}.bn2"


            add_node(conv1, block.conv1)
            add_node(bn1, block.bn1)
            add_node(conv2, block.conv2)
            add_node(bn2, block.bn2)


            G.add_edge(current_node, layer_mapping[conv1])
            G.add_edge(layer_mapping[conv1], layer_mapping[bn1])
            G.add_edge(layer_mapping[bn1], layer_mapping[conv2])
            G.add_edge(layer_mapping[conv2], layer_mapping[bn2])


            skip_connections[layer_mapping[bn2]].append(current_node)


            current_node = layer_mapping[bn2]


    add_node('avgpool', model.avgpool)
    add_node('fc', model.fc)

    G.add_edge(current_node, layer_mapping['avgpool'])
    G.add_edge(layer_mapping['avgpool'], layer_mapping['fc'])

    # 添加残差连接
    for target, sources in skip_connections.items():
        for source in sources:
            G.add_edge(source, target)


    return G


# VGG16图结构构造
def build_vgg16_graph_structure(model):
    G = nx.DiGraph()
    layer_mapping = {}  # 记录节点名称与节点 ID 的映射
    node_id = 0

    def add_node(name, module):
        nonlocal node_id
        G.add_node(node_id, name=name)
        layer_mapping[name] = node_id
        node_id += 1

    # 定义需要保留的层类型
    valid_features_types = (nn.Conv2d, nn.BatchNorm2d, nn.MaxPool2d)
    valid_classifier_types = (nn.Linear,)

    feature_nodes = []
    for block_name in ["block1", "block2", "block3", "block4", "block5"]:
        block = getattr(model, block_name)
        # 遍历当前 block 内的各个子模块
        for child_name, module in block.named_children():
            if isinstance(module, valid_features_types):
                # 节点名称与模型定义一致
                node_name = f"{block_name}.{child_name}"
                add_node(node_name, module)
                feature_nodes.append(node_name)

    # 按照节点的前向顺序依次建立边
    for i in range(1, len(feature_nodes)):
        prev_node = feature_nodes[i - 1]
        curr_node = feature_nodes[i]
        G.add_edge(layer_mapping[prev_node], layer_mapping[curr_node])

    classifier_nodes = []
    for child_name, module in model.classifier.named_children():
        if isinstance(module, valid_classifier_types):
            node_name = f"classifier.{child_name}"
            add_node(node_name, module)
            classifier_nodes.append(node_name)


    if feature_nodes and classifier_nodes:
        G.add_edge(layer_mapping[feature_nodes[-1]], layer_mapping[classifier_nodes[0]])
    for i in range(1, len(classifier_nodes)):
        prev_node = classifier_nodes[i - 1]
        curr_node = classifier_nodes[i]
        G.add_edge(layer_mapping[prev_node], layer_mapping[curr_node])

    return G


def build_resnet34_graph_structure(model):
    G = nx.DiGraph()
    layer_id = 0
    layer_mapping = {}
    skip_connections = defaultdict(list)

    def add_node(name, layer):
        nonlocal layer_id
        G.add_node(layer_id, name=name)
        layer_mapping[name] = layer_id
        layer_id += 1

    # 添加初始层
    add_node('conv1', model.conv1)
    add_node('bn1', model.bn1)
    add_node('maxpool', model.maxpool)

    G.add_edge(layer_mapping['conv1'], layer_mapping['bn1'])
    G.add_edge(layer_mapping['bn1'], layer_mapping['maxpool'])
    current_node = layer_mapping['maxpool']

    for layer_name in ['layer1', 'layer2', 'layer3', 'layer4']:
        layer = getattr(model, layer_name)

        for block_idx, block in enumerate(layer):
            block_prefix = f"{layer_name}.{block_idx}"


            conv1 = f"{block_prefix}.conv1"
            bn1 = f"{block_prefix}.bn1"
            conv2 = f"{block_prefix}.conv2"
            bn2 = f"{block_prefix}.bn2"

            add_node(conv1, block.conv1)
            add_node(bn1, block.bn1)
            add_node(conv2, block.conv2)
            add_node(bn2, block.bn2)

            G.add_edge(current_node, layer_mapping[conv1])
            G.add_edge(layer_mapping[conv1], layer_mapping[bn1])
            G.add_edge(layer_mapping[bn1], layer_mapping[conv2])
            G.add_edge(layer_mapping[conv2], layer_mapping[bn2])

            if not isinstance(block.shortcut, nn.Sequential) or len(block.shortcut) > 0:
                shortcut_name = f"{block_prefix}.shortcut"
                add_node(shortcut_name, block.shortcut)
                G.add_edge(current_node, layer_mapping[shortcut_name])
                skip_connections[layer_mapping[bn2]].append(layer_mapping[shortcut_name])
            else:
                skip_connections[layer_mapping[bn2]].append(current_node)

            current_node = layer_mapping[bn2]

    add_node('avgpool', model.avgpool)
    add_node('fc', model.fc)

    G.add_edge(current_node, layer_mapping['avgpool'])
    G.add_edge(layer_mapping['avgpool'], layer_mapping['fc'])

    for target, sources in skip_connections.items():
        for source in sources:
            G.add_edge(source, target)

    return G


def build_resnet50_graph_structure(model):
    G = nx.DiGraph()
    layer_id = 0
    layer_mapping = {}
    skip_connections = defaultdict(list)

    def add_node(name, layer):
        nonlocal layer_id
        G.add_node(layer_id, name=name)
        layer_mapping[name] = layer_id
        layer_id += 1

    # 添加初始层
    add_node('conv1', model.conv1)
    add_node('bn1', model.bn1)
    add_node('maxpool', model.maxpool)

    G.add_edge(layer_mapping['conv1'], layer_mapping['bn1'])
    G.add_edge(layer_mapping['bn1'], layer_mapping['maxpool'])
    current_node = layer_mapping['maxpool']

    # 遍历每个 layer
    for layer_name in ['layer1', 'layer2', 'layer3', 'layer4']:
        layer = getattr(model, layer_name)

        for block_idx, block in enumerate(layer):
            prefix = f"{layer_name}.{block_idx}"

            conv1 = f"{prefix}.conv1"
            bn1 = f"{prefix}.bn1"
            conv2 = f"{prefix}.conv2"
            bn2 = f"{prefix}.bn2"
            conv3 = f"{prefix}.conv3"
            bn3 = f"{prefix}.bn3"


            add_node(conv1, block.conv1)
            add_node(bn1, block.bn1)
            add_node(conv2, block.conv2)
            add_node(bn2, block.bn2)
            add_node(conv3, block.conv3)
            add_node(bn3, block.bn3)


            G.add_edge(current_node, layer_mapping[conv1])
            G.add_edge(layer_mapping[conv1], layer_mapping[bn1])
            G.add_edge(layer_mapping[bn1], layer_mapping[conv2])
            G.add_edge(layer_mapping[conv2], layer_mapping[bn2])
            G.add_edge(layer_mapping[bn2], layer_mapping[conv3])
            G.add_edge(layer_mapping[conv3], layer_mapping[bn3])


            if hasattr(block, "shortcut") and isinstance(block.shortcut, nn.Sequential) and len(block.shortcut) > 0:
                shortcut_name = f"{prefix}.shortcut"
                add_node(shortcut_name, block.shortcut)
                G.add_edge(current_node, layer_mapping[shortcut_name])
                skip_connections[layer_mapping[bn3]].append(layer_mapping[shortcut_name])
            else:
                skip_connections[layer_mapping[bn3]].append(current_node)

            # 更新 current_node
            current_node = layer_mapping[bn3]


    add_node('avgpool', model.avgpool)
    add_node('fc', model.fc)

    G.add_edge(current_node, layer_mapping['avgpool'])
    G.add_edge(layer_mapping['avgpool'], layer_mapping['fc'])


    for target, sources in skip_connections.items():
        for source in sources:
            G.add_edge(source, target)

    return G


