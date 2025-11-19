import torch
import torch.nn as nn
from torch_geometric.nn import SAGEConv
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool
from collections import OrderedDict

class GraphSAGE(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GraphSAGE, self).__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = torch.relu(x)
        x = self.conv2(x, edge_index)
        x = global_mean_pool(x, data.batch)
        return x

class BasicBlock(nn.Module):
    def __init__(self,in_channels,out_channels,stride=[1,1],padding=1) -> None:
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels,out_channels,kernel_size=3,stride=stride[0],padding=padding,bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels,out_channels,kernel_size=3,stride=stride[1],padding=padding,bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential()
        if stride[0] != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride[0], bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNet18(nn.Module):
    def __init__(self, BasicBlock, num_classes=10) -> None:
        super(ResNet18, self).__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3,64,kernel_size=7,stride=2,padding=3,bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)
        self.layer1 = self._make_layer(BasicBlock,64,[[1,1],[1,1]])
        self.layer2 = self._make_layer(BasicBlock,128,[[2,1],[1,1]])
        self.layer3 = self._make_layer(BasicBlock,256,[[2,1],[1,1]])
        self.layer4 = self._make_layer(BasicBlock,512,[[2,1],[1,1]])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, block , out_channels, strides):
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels
        return nn.Sequential(*layers)
    
    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = out.reshape(x.shape[0], -1)
        out = self.fc(out)
        return out

class ResNet56(nn.Module):
    def __init__(self, block=BasicBlock, num_classes=10):
        super(ResNet56, self).__init__()
        self.in_channels = 16
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        n = 9
        self.layer1 = self._make_layer(block, 16, n, stride=[1, 1])
        self.layer2 = self._make_layer(block, 32, n, stride=[2, 1])
        self.layer3 = self._make_layer(block, 64, n, stride=[2, 1])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

    def _make_layer(self, block, out_channels, blocks, stride):
        layers = []
        layers.append(block(self.in_channels, out_channels, stride))
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels, stride=[1, 1]))
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out

class VGG16(nn.Module):
    def __init__(self, num_classes=10):
        super(VGG16, self).__init__()
        self.block1 = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(3, 64, kernel_size=3, padding=1)),
            ("bn1", nn.BatchNorm2d(64)),
            ("relu1", nn.ReLU(inplace=True)),
            ("conv2", nn.Conv2d(64, 64, kernel_size=3, padding=1)),
            ("bn2", nn.BatchNorm2d(64)),
            ("relu2", nn.ReLU(inplace=True)),
            ("pool", nn.MaxPool2d(kernel_size=2, stride=2))
        ]))
        self.block2 = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(64, 128, kernel_size=3, padding=1)),
            ("bn1", nn.BatchNorm2d(128)),
            ("relu1", nn.ReLU(inplace=True)),
            ("conv2", nn.Conv2d(128, 128, kernel_size=3, padding=1)),
            ("bn2", nn.BatchNorm2d(128)),
            ("relu2", nn.ReLU(inplace=True)),
            ("pool", nn.MaxPool2d(kernel_size=2, stride=2))
        ]))
        self.block3 = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(128, 256, kernel_size=3, padding=1)),
            ("bn1", nn.BatchNorm2d(256)),
            ("relu1", nn.ReLU(inplace=True)),
            ("conv2", nn.Conv2d(256, 256, kernel_size=3, padding=1)),
            ("bn2", nn.BatchNorm2d(256)),
            ("relu2", nn.ReLU(inplace=True)),
            ("conv3", nn.Conv2d(256, 256, kernel_size=3, padding=1)),
            ("bn3", nn.BatchNorm2d(256)),
            ("relu3", nn.ReLU(inplace=True)),
            ("pool", nn.MaxPool2d(kernel_size=2, stride=2))
        ]))
        self.block4 = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(256, 512, kernel_size=3, padding=1)),
            ("bn1", nn.BatchNorm2d(512)),
            ("relu1", nn.ReLU(inplace=True)),
            ("conv2", nn.Conv2d(512, 512, kernel_size=3, padding=1)),
            ("bn2", nn.BatchNorm2d(512)),
            ("relu2", nn.ReLU(inplace=True)),
            ("conv3", nn.Conv2d(512, 512, kernel_size=3, padding=1)),
            ("bn3", nn.BatchNorm2d(512)),
            ("relu3", nn.ReLU(inplace=True)),
            ("pool", nn.MaxPool2d(kernel_size=2, stride=2))
        ]))
        self.block5 = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(512, 512, kernel_size=3, padding=1)),
            ("bn1", nn.BatchNorm2d(512)),
            ("relu1", nn.ReLU(inplace=True)),
            ("conv2", nn.Conv2d(512, 512, kernel_size=3, padding=1)),
            ("bn2", nn.BatchNorm2d(512)),
            ("relu2", nn.ReLU(inplace=True)),
            ("conv3", nn.Conv2d(512, 512, kernel_size=3, padding=1)),
            ("bn3", nn.BatchNorm2d(512)),
            ("relu3", nn.ReLU(inplace=True)),
            ("pool", nn.MaxPool2d(kernel_size=2, stride=2))
        ]))
        self.classifier = nn.Sequential(OrderedDict([
            ("flatten", nn.Flatten()),
            ("fc", nn.Linear(512, num_classes))
        ]))

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.classifier(x)
        return x

class ResNet34(nn.Module):
    def __init__(self, block, num_classes=1000) -> None:
        super(ResNet34, self).__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, [[1,1]] * 3)
        self.layer2 = self._make_layer(block, 128, [[2,1]] + [[1,1]] * 3)
        self.layer3 = self._make_layer(block, 256, [[2,1]] + [[1,1]] * 5)
        self.layer4 = self._make_layer(block, 512, [[2,1]] + [[1,1]] * 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, block, out_channels, strides):
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = out.reshape(x.shape[0], -1)
        out = self.fc(out)
        return out

class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1) -> None:
        super(Bottleneck, self).__init__()
        mid_channels = out_channels
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * 4)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels * 4:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * 4, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * 4)
            )

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        out += identity
        out = self.relu(out)
        return out

class ResNet50(nn.Module):
    def __init__(self, block, num_classes=1000):
        super(ResNet50, self).__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, 3, stride=1)
        self.layer2 = self._make_layer(block, 128, 4, stride=2)
        self.layer3 = self._make_layer(block, 256, 6, stride=2)
        self.layer4 = self._make_layer(block, 512, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * 4, num_classes)

    def _make_layer(self, block, out_channels, blocks, stride):
        strides = [stride] + [1] * (blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_channels, out_channels, s))
            self.in_channels = out_channels * 4
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = out.reshape(out.size(0), -1)
        out = self.fc(out)
        return out

class ResNet50_Hash(nn.Module):
    def __init__(self, block, hash_bit=64):
        super(ResNet50_Hash, self).__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, 3, stride=1)
        self.layer2 = self._make_layer(block, 128, 4, stride=2)
        self.layer3 = self._make_layer(block, 256, 6, stride=2)
        self.layer4 = self._make_layer(block, 512, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * 4, hash_bit)

    def _make_layer(self, block, out_channels, blocks, stride):
        strides = [stride] + [1] * (blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_channels, out_channels, s))
            self.in_channels = out_channels * 4
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = out.reshape(out.size(0), -1)
        hash_code = self.fc(out)
        hash_code = torch.tanh(hash_code)
        return hash_code

class VGG16_hash(nn.Module):
    def __init__(self, hash_bits=64):
        super(VGG16_hash, self).__init__()
        self.block1 = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(3, 64, kernel_size=3, padding=1)),
            ("bn1", nn.BatchNorm2d(64)),
            ("relu1", nn.ReLU(inplace=True)),
            ("conv2", nn.Conv2d(64, 64, kernel_size=3, padding=1)),
            ("bn2", nn.BatchNorm2d(64)),
            ("relu2", nn.ReLU(inplace=True)),
            ("pool", nn.MaxPool2d(kernel_size=2, stride=2))
        ]))
        self.block2 = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(64, 128, kernel_size=3, padding=1)),
            ("bn1", nn.BatchNorm2d(128)),
            ("relu1", nn.ReLU(inplace=True)),
            ("conv2", nn.Conv2d(128, 128, kernel_size=3, padding=1)),
            ("bn2", nn.BatchNorm2d(128)),
            ("relu2", nn.ReLU(inplace=True)),
            ("pool", nn.MaxPool2d(kernel_size=2, stride=2))
        ]))
        self.block3 = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(128, 256, kernel_size=3, padding=1)),
            ("bn1", nn.BatchNorm2d(256)),
            ("relu1", nn.ReLU(inplace=True)),
            ("conv2", nn.Conv2d(256, 256, kernel_size=3, padding=1)),
            ("bn2", nn.BatchNorm2d(256)),
            ("relu2", nn.ReLU(inplace=True)),
            ("conv3", nn.Conv2d(256, 256, kernel_size=3, padding=1)),
            ("bn3", nn.BatchNorm2d(256)),
            ("relu3", nn.ReLU(inplace=True)),
            ("pool", nn.MaxPool2d(kernel_size=2, stride=2))
        ]))
        self.block4 = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(256, 512, kernel_size=3, padding=1)),
            ("bn1", nn.BatchNorm2d(512)),
            ("relu1", nn.ReLU(inplace=True)),
            ("conv2", nn.Conv2d(512, 512, kernel_size=3, padding=1)),
            ("bn2", nn.BatchNorm2d(512)),
            ("relu2", nn.ReLU(inplace=True)),
            ("conv3", nn.Conv2d(512, 512, kernel_size=3, padding=1)),
            ("bn3", nn.BatchNorm2d(512)),
            ("relu3", nn.ReLU(inplace=True)),
            ("pool", nn.MaxPool2d(kernel_size=2, stride=2))
        ]))
        self.block5 = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(512, 512, kernel_size=3, padding=1)),
            ("bn1", nn.BatchNorm2d(512)),
            ("relu1", nn.ReLU(inplace=True)),
            ("conv2", nn.Conv2d(512, 512, kernel_size=3, padding=1)),
            ("bn2", nn.BatchNorm2d(512)),
            ("relu2", nn.ReLU(inplace=True)),
            ("conv3", nn.Conv2d(512, 512, kernel_size=3, padding=1)),
            ("bn3", nn.BatchNorm2d(512)),
            ("relu3", nn.ReLU(inplace=True)),
            ("pool", nn.MaxPool2d(kernel_size=2, stride=2))
        ]))
        self.classifier = nn.Sequential(OrderedDict([
            ("flatten", nn.Flatten()),
            ("fc", nn.Linear(512, hash_bits))
        ]))

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.classifier(x)
        return x

if __name__ == '__main__':
    vgg16 = VGG16_hash(hash_bits=64)
    print(vgg16)


