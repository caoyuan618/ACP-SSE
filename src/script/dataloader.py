from utils.graph import *

# Graph data for the original model
def get_ori_data(model_G, target_length):
    data = build_graph_ori(model_G, target_length, None)
    return data

# Build positive samples
def load_pos_data(file, device,model_G,l1_norm,target_length):
    pos_data_list = []
    # prune_rate_dicts = get_rate_res56(file)
    prune_rate_dicts = get_rate_vgg16(file)
    for i, prune_rates in enumerate(prune_rate_dicts):
        layer_feature_dict = model_filters_kept(l1_norm, prune_rates, device)
        # Build graph data for the model
        data = build_graph(model_G, target_length, layer_feature_dict)

        pos_data_list.append(data)
    return pos_data_list

# Build negative samples
def load_neg_data(file, device, model_G,target_length):
    neg_data_list = []
    # prune_rate_dicts = get_rate_res56(file)
    prune_rate_dicts = get_rate_vgg16(file)
    for i, prune_rates in enumerate(prune_rate_dicts):
        layer_feature_dict = random_filters_kept(prune_rates, device)
        # Build graph data for the model
        data = build_graph(model_G, target_length, layer_feature_dict)
        neg_data_list.append(data)
    return neg_data_list




