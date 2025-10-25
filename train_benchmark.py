#!/usr/bin/env python3
"""
PyTorch CPU vs MPS 训练时间对比测试

这个脚本展示了在CPU和MPS设备上训练相同模型的性能差异
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import time
import argparse
from typing import Dict, List, Tuple


class SimpleCNN(nn.Module):
    """简单的卷积神经网络用于性能测试"""

    def __init__(self, num_classes: int = 10):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 128 * 8 * 8)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


class LargeCNN(nn.Module):
    """更大的卷积神经网络用于性能测试，包含更多层和参数"""

    def __init__(self, num_classes: int = 10):
        super(LargeCNN, self).__init__()

        # 特征提取部分 - 更深的网络
        self.features = nn.Sequential(
            # 第一块
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),

            # 第二块
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),

            # 第三块
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),

            # 第四块
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),
        )

        # 分类器部分 - 更宽的全连接层
        self.classifier = nn.Sequential(
            nn.Linear(512 * 4 * 4, 2048),
            nn.BatchNorm1d(2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(2048, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

        # 初始化权重
        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)


class VeryLargeCNN(nn.Module):
    """非常大的卷积神经网络，使用残差连接和注意力机制"""

    def __init__(self, num_classes: int = 10):
        super(VeryLargeCNN, self).__init__()

        # 初始卷积层
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 残差块
        self.layer1 = self._make_layer(64, 64, 3)
        self.layer2 = self._make_layer(64, 128, 4, stride=2)
        self.layer3 = self._make_layer(128, 256, 6, stride=2)
        self.layer4 = self._make_layer(256, 512, 3, stride=2)

        # 全局平均池化和分类器
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(512, 256)
        self.fc2 = nn.Linear(256, num_classes)

        # 注意力机制
        self.attention = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=1),
            nn.Sigmoid()
        )

        self._initialize_weights()

    def _make_layer(self, in_channels: int, out_channels: int, blocks: int, stride: int = 1):
        layers = []

        # 第一个块可能需要下采样
        if stride != 1 or in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            downsample = None

        layers.append(ResidualBlock(in_channels, out_channels, stride, downsample))

        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # 应用注意力机制
        attention_weights = self.attention(x)
        x = x * attention_weights

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)


class ResidualBlock(nn.Module):
    """残差块"""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, downsample=None):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class SyntheticDataset(Dataset):
    """合成数据集用于性能测试"""

    def __init__(self, num_samples: int = 1000, image_size: Tuple[int, int, int] = (3, 64, 64), num_classes: int = 10):
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_classes = num_classes

        # 生成随机数据
        self.images = torch.randn(num_samples, *image_size)
        self.labels = torch.randint(0, num_classes, (num_samples,))

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.images[idx], self.labels[idx]


class TrainingBenchmark:
    """训练基准测试类"""

    def __init__(self, device: str = 'cpu', model_type: str = 'simple'):
        self.device = torch.device(device)
        self.model_type = model_type

        # 根据模型类型选择不同的模型
        if model_type == 'simple':
            self.model = SimpleCNN().to(self.device)
            param_count = sum(p.numel() for p in self.model.parameters())
            print(f"使用简单模型 (SimpleCNN) - 参数量: {param_count:,}")
        elif model_type == 'large':
            self.model = LargeCNN().to(self.device)
            param_count = sum(p.numel() for p in self.model.parameters())
            print(f"使用大型模型 (LargeCNN) - 参数量: {param_count:,}")
        elif model_type == 'very_large':
            self.model = VeryLargeCNN().to(self.device)
            param_count = sum(p.numel() for p in self.model.parameters())
            print(f"使用超大型模型 (VeryLargeCNN) - 参数量: {param_count:,}")
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")

        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)

        print(f"初始化模型在设备: {self.device}")
        if self.device.type == 'mps':
            print(f"MPS可用: {torch.backends.mps.is_available()}")
            print(f"MPS构建: {torch.backends.mps.is_built()}")

    def train_epoch(self, train_loader: DataLoader) -> float:
        """训练一个epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()

            # 计算准确率
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            if batch_idx % 10 == 0:
                print(f'Batch {batch_idx}/{len(train_loader)} Loss: {loss.item():.4f}')

        epoch_loss = running_loss / len(train_loader)
        accuracy = 100. * correct / total

        return epoch_loss, accuracy

    def run_training(self, num_epochs: int = 1, batch_size: int = 32) -> Dict:
        """运行训练过程并返回统计信息"""
        print(f"\n开始训练 {num_epochs} 个epochs, batch size: {batch_size}")
        print(f"设备: {self.device}")

        # 创建数据加载器
        train_dataset = SyntheticDataset(num_samples=1000)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        training_times = []
        losses = []
        accuracies = []

        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")

            epoch_start_time = time.time()
            epoch_loss, epoch_accuracy = self.train_epoch(train_loader)
            epoch_end_time = time.time()

            epoch_time = epoch_end_time - epoch_start_time
            training_times.append(epoch_time)
            losses.append(epoch_loss)
            accuracies.append(epoch_accuracy)

            print(f'Epoch {epoch + 1} 完成 - 时间: {epoch_time:.2f}s, '
                  f'损失: {epoch_loss:.4f}, 准确率: {epoch_accuracy:.2f}%')

        total_time = sum(training_times)
        avg_time_per_epoch = total_time / num_epochs

        return {
            'device': str(self.device),
            'total_time': total_time,
            'avg_time_per_epoch': avg_time_per_epoch,
            'training_times': training_times,
            'final_loss': losses[-1],
            'final_accuracy': accuracies[-1],
            'all_losses': losses,
            'all_accuracies': accuracies
        }


def compare_devices(num_epochs: int = 1, batch_size: int = 32, model_type: str = 'simple') -> None:
    """对比CPU和MPS的训练性能"""
    print("=" * 60)
    print("PyTorch CPU vs MPS 训练性能对比")
    print("=" * 60)

    # 检查系统信息
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    print(f"MPS可用: {torch.backends.mps.is_available()}")
    print(f"MPS构建: {torch.backends.mps.is_built()}")
    print(f"模型类型: {model_type}")

    # 设置随机种子以确保公平比较
    torch.manual_seed(42)
    np.random.seed(42)

    results = []

    # CPU训练
    print("\n" + "=" * 40)
    print("CPU 训练")
    print("=" * 40)
    try:
        cpu_benchmark = TrainingBenchmark(device='cpu', model_type=model_type)
        cpu_results = cpu_benchmark.run_training(num_epochs=num_epochs, batch_size=batch_size)
        results.append(cpu_results)
    except Exception as e:
        print(f"CPU训练出错: {e}")

    # MPS训练 (仅当可用时)
    if torch.backends.mps.is_available():
        print("\n" + "=" * 40)
        print("MPS 训练")
        print("=" * 40)
        try:
            mps_benchmark = TrainingBenchmark(device='mps', model_type=model_type)
            mps_results = mps_benchmark.run_training(num_epochs=num_epochs, batch_size=batch_size)
            results.append(mps_results)
        except Exception as e:
            print(f"MPS训练出错: {e}")
    else:
        print("\nMPS不可用，跳过MPS训练")

    # 打印对比结果
    if len(results) >= 2:
        print("\n" + "=" * 60)
        print("训练性能对比结果")
        print("=" * 60)

        for i, result in enumerate(results):
            print(f"\n{result['device'].upper()} 结果:")
            print(f"  总训练时间: {result['total_time']:.2f} 秒")
            print(f"  平均每epoch时间: {result['avg_time_per_epoch']:.2f} 秒")
            print(f"  最终损失: {result['final_loss']:.4f}")
            print(f"  最终准确率: {result['final_accuracy']:.2f}%")

        # 计算性能差异
        if len(results) == 2:
            cpu_time = results[0]['total_time']
            mps_time = results[1]['total_time']
            speedup = cpu_time / mps_time
            print(f"\n性能对比:")
            print(f"  MPS比CPU快 {speedup:.2f} 倍")
            print(f"  CPU用时: {cpu_time:.2f}s, MPS用时: {mps_time:.2f}s")
            print(f"  时间节省: {((cpu_time - mps_time) / cpu_time * 100):.1f}%")
    else:
        print("\n只有一个设备可用，无法进行对比")


def main():
    parser = argparse.ArgumentParser(description='PyTorch CPU vs MPS 训练性能对比')
    parser.add_argument('--epochs', type=int, default=1, help='训练epochs数量')
    parser.add_argument('--batch_size', type=int, default=32, help='batch大小')
    parser.add_argument('--model_type', type=str, default='simple', choices=['simple', 'large', 'very_large'],
                       help='模型类型: simple(简单), large(大型), very_large(超大型)')
    parser.add_argument('--cpu_only', action='store_true', help='仅测试CPU')
    parser.add_argument('--mps_only', action='store_true', help='仅测试MPS')

    args = parser.parse_args()

    if args.cpu_only:
        print(f"仅测试CPU性能 - 模型类型: {args.model_type}")
        torch.manual_seed(42)
        np.random.seed(42)
        benchmark = TrainingBenchmark(device='cpu', model_type=args.model_type)
        results = benchmark.run_training(num_epochs=args.epochs, batch_size=args.batch_size)
        print(f"\nCPU训练完成 - 总时间: {results['total_time']:.2f}s")

    elif args.mps_only:
        print(f"仅测试MPS性能 - 模型类型: {args.model_type}")
        if torch.backends.mps.is_available():
            torch.manual_seed(42)
            np.random.seed(42)
            benchmark = TrainingBenchmark(device='mps', model_type=args.model_type)
            results = benchmark.run_training(num_epochs=args.epochs, batch_size=args.batch_size)
            print(f"\nMPS训练完成 - 总时间: {results['total_time']:.2f}s")
        else:
            print("MPS不可用")

    else:
        compare_devices(num_epochs=args.epochs, batch_size=args.batch_size, model_type=args.model_type)


if __name__ == '__main__':
    main()