

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
import time
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# -------------------------- 1. 设备配置 --------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

# -------------------------- 2. 稳定的热图像预处理 --------------------------
class StableThermalToRGB:
    """稳定的热图像转换，避免数值问题"""
    def __call__(self, thermal_img):
        if isinstance(thermal_img, Image.Image):
            img_array = np.array(thermal_img, dtype=np.float32)
        else:
            img_array = thermal_img.astype(np.float32)
            
        # 如果已经是三通道，直接返回
        if len(img_array.shape) == 3 and img_array.shape[2] == 3:
            return thermal_img
            
        # 单通道处理
        if len(img_array.shape) == 2:
            # 更稳定的归一化
            img_min, img_max = img_array.min(), img_array.max()
            if img_max - img_min < 1e-6:  # 避免除零
                normalized = np.zeros_like(img_array)
            else:
                normalized = (img_array - img_min) / (img_max - img_min)
            
            # 简单的灰度到RGB映射，避免复杂计算
            rgb_array = np.stack([normalized, normalized, normalized], axis=-1)
            rgb_array = (rgb_array * 255).astype(np.uint8)
            return Image.fromarray(rgb_array)
        
        return thermal_img

# 更稳定的数据增强
thermal_train_transform = transforms.Compose([
    transforms.Resize((416, 416)),  # CSPDarkNet通常使用416x416输入
    StableThermalToRGB(),
    transforms.RandomHorizontalFlip(p=0.3),
    transforms.RandomRotation(5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),  # 增加颜色扰动
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet标准归一化
])

thermal_val_test_transform = transforms.Compose([
    transforms.Resize((416, 416)),
    StableThermalToRGB(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# -------------------------- 3. 数据集加载 --------------------------
try:
    train_dataset = datasets.ImageFolder(
        root='E:/all image/dataset+/train', 
        transform=thermal_train_transform
    )
    val_dataset = datasets.ImageFolder(
        root='E:/all image/dataset+/val', 
        transform=thermal_val_test_transform
    )
    test_dataset = datasets.ImageFolder(
        root='E:/all image/dataset+/test', 
        transform=thermal_val_test_transform
    )
    
    print(f"热图像数据集加载成功：")
    print(f"训练集：{len(train_dataset)}张图片，类别：{train_dataset.classes}")
    print(f"验证集：{len(val_dataset)}张图片")
    print(f"测试集：{len(test_dataset)}张图片")
    
    # 类别分布
    train_counts = np.bincount(train_dataset.targets)
    print(f"训练集类别分布：{dict(zip(train_dataset.classes, train_counts))}")
        
except Exception as e:
    print(f"数据集加载错误: {e}")
    exit()

# -------------------------- 4. 稳定的类别权重 --------------------------
class_counts = np.bincount(train_dataset.targets)
class_weights = torch.FloatTensor(
    np.sqrt(1.0 / (class_counts + 1e-6))
).to(device)
class_weights = class_weights / class_weights.sum() * len(class_counts)

print(f"类别权重：{class_weights.cpu().numpy()}（对应类别{train_dataset.classes}）")

# -------------------------- 5. 数据加载器 --------------------------
batch_size = 8  # CSPDarkNet参数量较大，减小批次大小

train_loader = DataLoader(
    train_dataset, 
    batch_size=batch_size,
    shuffle=True, 
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset, 
    batch_size=batch_size,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

test_loader = DataLoader(
    test_dataset, 
    batch_size=batch_size,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

print(f"使用批次大小：{batch_size}")

# -------------------------- 6. 稳定的损失函数 --------------------------
class StableCrossEntropyLoss(nn.Module):
    """稳定的交叉熵损失，避免数值问题"""
    def __init__(self, weight=None, reduction='mean'):
        super().__init__()
        self.weight = weight
        self.reduction = reduction

    def forward(self, inputs, targets):
        log_probs = F.log_softmax(inputs, dim=-1)
        loss = F.nll_loss(log_probs, targets, weight=self.weight, reduction=self.reduction)
        return loss

# -------------------------- 7. CSPDarkNet模型实现 --------------------------
class ConvBNSiLU(nn.Module):
    """卷积+批归一化+SiLU激活"""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, groups=1):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, 
                             padding, groups=groups, bias=False)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Bottleneck(nn.Module):
    """标准瓶颈块"""
    def __init__(self, in_channels, out_channels, shortcut=True):
        super().__init__()
        mid_channels = out_channels // 2
        self.conv1 = ConvBNSiLU(in_channels, mid_channels, 1)
        self.conv2 = ConvBNSiLU(mid_channels, out_channels, 3)
        self.shortcut = shortcut and in_channels == out_channels

    def forward(self, x):
        if self.shortcut:
            return x + self.conv2(self.conv1(x))
        else:
            return self.conv2(self.conv1(x))

class CSPLayer(nn.Module):
    """CSP (Cross Stage Partial) 层"""
    def __init__(self, in_channels, out_channels, n_bottlenecks=1, shortcut=True):
        super().__init__()
        mid_channels = out_channels // 2
        self.conv1 = ConvBNSiLU(in_channels, mid_channels, 1)
        self.conv2 = nn.Conv2d(in_channels, mid_channels, 1, 1, 0, bias=False)
        self.conv3 = nn.Conv2d(mid_channels, mid_channels, 1, 1, 0, bias=False)
        
        self.bn = nn.BatchNorm2d(2 * mid_channels)
        self.act = nn.SiLU(inplace=True)
        self.conv4 = ConvBNSiLU(2 * mid_channels, out_channels, 1)
        
        # 瓶颈块
        self.bottlenecks = nn.Sequential(*[
            Bottleneck(mid_channels, mid_channels, shortcut) 
            for _ in range(n_bottlenecks)
        ])

    def forward(self, x):
        y1 = self.conv3(self.bottlenecks(self.conv1(x)))
        y2 = self.conv2(x)
        y = torch.cat((y1, y2), dim=1)
        y = self.conv4(self.act(self.bn(y)))
        return y

class SPPF(nn.Module):
    """空间金字塔池化快速版"""
    def __init__(self, in_channels, out_channels, kernel_sizes=[5, 9, 13]):
        super().__init__()
        mid_channels = in_channels // 2
        self.conv1 = ConvBNSiLU(in_channels, mid_channels, 1)
        self.conv2 = ConvBNSiLU(mid_channels * (len(kernel_sizes) + 1), out_channels, 1)
        
        self.pools = nn.ModuleList([
            nn.MaxPool2d(kernel_size=k, stride=1, padding=k//2)
            for k in kernel_sizes
        ])

    def forward(self, x):
        x = self.conv1(x)
        pool_outputs = [x]
        for pool in self.pools:
            pool_outputs.append(pool(x))
        x = torch.cat(pool_outputs, dim=1)
        x = self.conv2(x)
        return x

class CSPDarkNet(nn.Module):
    """CSPDarkNet分类模型"""
    def __init__(self, num_classes=2, channels=[64, 128, 256, 512, 1024]):
        super().__init__()
        
        # 主干网络
        self.stem = ConvBNSiLU(3, 32, 3, stride=1)  # 416x416 -> 416x416
        self.stage1 = self._make_stage(32, channels[0], 1)  # 416x416 -> 208x208
        self.stage2 = self._make_stage(channels[0], channels[1], 2)  # 208x208 -> 104x104
        self.stage3 = self._make_stage(channels[1], channels[2], 8)  # 104x104 -> 52x52
        self.stage4 = self._make_stage(channels[2], channels[3], 8)  # 52x52 -> 26x26
        self.stage5 = self._make_stage(channels[3], channels[4], 4)  # 26x26 -> 13x13
        
        # SPPF和分类头
        self.sppf = SPPF(channels[4], channels[4])
        
        # 全局平均池化和分类器
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(channels[4], 512),
            nn.SiLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )
        
        # 权重初始化
        self._initialize_weights()

    def _make_stage(self, in_channels, out_channels, n_bottlenecks):
        return nn.Sequential(
            ConvBNSiLU(in_channels, out_channels, 3, stride=2),  # 下采样
            CSPLayer(out_channels, out_channels, n_bottlenecks)
        )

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

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.sppf(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

# 创建CSPDarkNet模型
model = CSPDarkNet(num_classes=len(train_dataset.classes)).to(device)
print("CSPDarkNet模型初始化完成")

# 模型冻结策略
def freeze_model_layers(model, freeze_ratio=0.5):
    """冻结模型前面的层"""
    total_layers = 6  # stem + 5个stage
    freeze_layers = int(total_layers * freeze_ratio)
    
    frozen_count = 0
    trainable_count = 0
    
    layers = [model.stem, model.stage1, model.stage2, model.stage3, model.stage4, model.stage5]
    
    for i, layer in enumerate(layers):
        if i < freeze_layers:
            for param in layer.parameters():
                param.requires_grad = False
                frozen_count += param.numel()
        else:
            for param in layer.parameters():
                param.requires_grad = True
                trainable_count += param.numel()
    
    # SPPF和分类器参数全部可训练
    for param in model.sppf.parameters():

    for param in model.classifier.parameters():
        trainable_count += param.numel()
        param.requires_grad = True
    
    print(f"CSPDarkNet参数冻结完成：")
    print(f"冻结比例: {freeze_ratio:.1%} ({freeze_layers}/{total_layers} 层)")
    print(f"冻结参数: {frozen_count/1024**2:.2f}M")
    print(f"可训练参数: {trainable_count/1024**2:.2f}M")

freeze_model_layers(model, freeze_ratio=0.5)

# -------------------------- 8. 稳定的训练策略 --------------------------
# CSPDarkNet优化器设置
optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-4,
    weight_decay=1e-4,
    betas=(0.9, 0.999)
)

# 学习率调度 - 使用余弦退火
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=30,  # 30个epoch
    eta_min=1e-6
)

# 使用稳定的损失函数
criterion = StableCrossEntropyLoss(weight=class_weights)

print("优化器、调度器、损失函数初始化完成")

# -------------------------- 9. 修复梯度爆炸的训练循环 --------------------------
class GradientMonitor:
    """梯度监控器"""
    def __init__(self, max_grad_norm=1.0):
        self.max_grad_norm = max_grad_norm
        self.grad_history = []
    
    def check_gradients(self, model):
        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        self.grad_history.append(total_norm)
        return total_norm

gradient_monitor = GradientMonitor(max_grad_norm=1.0)

num_epochs = 50  # CSPDarkNet需要更多训练轮次
best_val_acc = 0.0
best_val_loss = float('inf')

train_metrics = {'loss': [], 'acc': []}
val_metrics = {'loss': [], 'acc': []}

save_path = 'E:/all image/dataset+/stable_thermal_cspdarknet_model.pth'
print(f"\n开始稳定的热图像CSPDarkNet训练（共{num_epochs}个epoch）")
print(f"训练样本数：{len(train_dataset)}")

start_time = time.time()

for epoch in range(num_epochs):
    epoch_start = time.time()
    
    # 训练阶段
    model.train()
    train_total = 0
    train_correct = 0
    train_running_loss = 0.0
    grad_norms = []

    try:
        for batch_idx, (images, labels) in enumerate(train_loader):
            if images.shape[0] == 0:
                continue
                
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            loss.backward()
            
            # 检查梯度
            grad_norm = gradient_monitor.check_gradients(model)
            grad_norms.append(grad_norm)
            
            # 严格的梯度裁剪
            if grad_norm > gradient_monitor.max_grad_norm:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 
                    max_norm=gradient_monitor.max_grad_norm,
                    norm_type=2
                )
                print(f"⚠️ 梯度裁剪: {grad_norm:.2f} -> {gradient_monitor.max_grad_norm}")
            
            optimizer.step()
            
            train_running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        # 计算训练指标
        epoch_train_loss = train_running_loss / train_total if train_total > 0 else 0
        epoch_train_acc = train_correct / train_total if train_total > 0 else 0
        train_metrics['loss'].append(epoch_train_loss)
        train_metrics['acc'].append(epoch_train_acc)

        # 验证阶段
        model.eval()
        val_total = 0
        val_correct = 0
        val_running_loss = 0.0

        with torch.no_grad():
            for images, labels in val_loader:
                if images.shape[0] == 0:
                    continue
                    
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_running_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        epoch_val_loss = val_running_loss / val_total if val_total > 0 else 0
        epoch_val_acc = val_correct / val_total if val_total > 0 else 0
        val_metrics['loss'].append(epoch_val_loss)
        val_metrics['acc'].append(epoch_val_acc)

        # 学习率调整
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        epoch_time = time.time() - epoch_start
        avg_grad_norm = np.mean(grad_norms) if grad_norms else 0
        
        print(f"\nEpoch [{epoch+1:2d}/{num_epochs}] - {epoch_time:.1f}s")
        print(f"LR: {current_lr:.2e} | 平均梯度: {avg_grad_norm:.2f}")
        print(f"Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f}")
        print(f"Train Acc: {epoch_train_acc:.4f} | Val Acc: {epoch_val_acc:.4f}")

        # 保存最佳模型
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            best_val_loss = epoch_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': epoch_val_acc,
                'val_loss': epoch_val_loss
            }, save_path)
            print(f"✅ 保存最佳模型！准确率：{epoch_val_acc:.4f}")
            
    except Exception as e:
        print(f"训练过程中出现错误: {e}")
        # 如果出现NaN损失，重新初始化模型
        if 'NaN' in str(e):
            print("检测到NaN损失，重新初始化模型...")
            model = CSPDarkNet(num_classes=len(train_dataset.classes)).to(device)
            freeze_model_layers(model, freeze_ratio=0.5)
        continue

total_time = time.time() - start_time
print(f"\n总训练时间：{total_time/60:.2f}分钟")

