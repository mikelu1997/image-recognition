# 修复梯度爆炸问题的热图像EfficientNet-B0训练代码

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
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
    transforms.Resize((224, 224)),  # EfficientNet-B0使用224x224输入
    StableThermalToRGB(),
    transforms.RandomHorizontalFlip(p=0.3),
    transforms.RandomRotation(5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),  # 增强颜色扰动
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet标准归一化
])

thermal_val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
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
batch_size = 32  # EfficientNet-B0内存效率高，可以增加批次大小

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

# -------------------------- 7. EfficientNet-B0模型 --------------------------
class StableThermalEfficientNetB0(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        # 加载预训练的EfficientNet-B0
        original_model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        
        # 使用特征提取器
        self.features = original_model.features
        
        # 自适应池化层
        self.avgpool = original_model.avgpool
        
        # 修改分类器
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),  # EfficientNet使用dropout
            nn.Linear(original_model.classifier[1].in_features, num_classes)
        )
        
        # 更稳定的权重初始化
        self._initialize_classifier_weights()
    
    def _initialize_classifier_weights(self):
        """只初始化分类器的权重"""
        for m in self.classifier:
            if isinstance(m, nn.Linear):
        
    
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

# 创建模型
model = StableThermalEfficientNetB0(num_classes=len(train_dataset.classes)).to(device)
print("稳定的热图像EfficientNet-B0模型初始化完成")

# EfficientNet-B0的冻结策略
def freeze_model_layers(model, freeze_ratio=0.7):
    """冻结EfficientNet-B0的前面层"""
    # EfficientNet-B0 features包含多个MBConv块
    total_blocks = len(list(model.features.children()))
    freeze_blocks = int(total_blocks * freeze_ratio)
    
    frozen_count = 0

    # 冻结前面的blocks
    for i, child in enumerate(model.features.children()):
        if i < freeze_blocks:
            for param in child.parameters():
                param.requires_grad = False
                frozen_count += param.numel()
        else:
            for param in child.parameters():
                param.requires_grad = True
                trainable_count += param.numel()
    
    # 分类器参数全部可训练
    for param in model.classifier.parameters():
        trainable_count += param.numel()
        param.requires_grad = True
    
    print(f"EfficientNet-B0参数冻结完成：")
    print(f"冻结比例: {freeze_ratio:.1%} ({freeze_blocks}/{total_blocks} 块)")
    print(f"冻结参数: {frozen_count/1024**2:.2f}M")
    print(f"可训练参数: {trainable_count/1024**2:.2f}M")

freeze_model_layers(model, freeze_ratio=0.7)

# -------------------------- 8. 稳定的训练策略 --------------------------
# EfficientNet-B0优化器设置
optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-4,  # 较小的学习率
    weight_decay=1e-5,  # 较小的权重衰减
    betas=(0.9, 0.999)
)

# 学习率调度 - 使用余弦退火
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer,
    T_0=10,  # 初始周期
    T_mult=2,  # 周期倍增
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

num_epochs = 40  # EfficientNet-B0收敛较快
best_val_acc = 0.0
best_val_loss = float('inf')

train_metrics = {'loss': [], 'acc': []}
val_metrics = {'loss': [], 'acc': []}

save_path = 'E:/all image/dataset+/stable_thermal_efficientnet_b0_model.pth'
print(f"\n开始稳定的热图像EfficientNet-B0训练（共{num_epochs}个epoch）")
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
            model = StableThermalEfficientNetB0(num_classes=len(train_dataset.classes)).to(device)
            freeze_model_layers(model, freeze_ratio=0.7)
        continue

total_time = time.time() - start_time
print(f"\n总训练时间：{total_time/60:.2f}分钟")

# -------------------------- 10. 模型评估 --------------------------
print("\n" + "="*60)
print("开始模型评估")

try:
    checkpoint = torch.load(save_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    test_total = 0
    test_correct = 0
    test_predictions = []
    test_targets = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            if images.shape[0] == 0:
                continue
                
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()
            test_predictions.extend(predicted.cpu().numpy())
            test_targets.extend(labels.cpu().numpy())

    if test_total > 0:
        test_acc = test_correct / test_total
        
        print(f"\n📊 模型评估结果")
        print("="*40)
        print(f"最终测试准确率：{100 * test_acc:.2f}%")
        print(f"最佳验证准确率：{100 * best_val_acc:.2f}%")
        
        print(f"\n详细分类报告：")
        print(classification_report(test_targets, test_predictions, 
                                  target_names=train_dataset.classes))
        
        # 绘制混淆矩阵
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(test_targets, test_predictions)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=train_dataset.classes,
                   yticklabels=train_dataset.classes)
        plt.title('EfficientNet-B0 混淆矩阵')
        plt.ylabel('真实标签')
        plt.xlabel('预测标签')
        plt.show()
        
    else:
        print("测试集为空")
        
except Exception as e:
    print(f"评估过程中出现错误: {e}")

print("="*60)

