

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.models import vit_b_16, ViT_B_16_Weights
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
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**2:.2f} MB")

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
    transforms.Resize((224, 224)),
    StableThermalToRGB(),
    transforms.RandomHorizontalFlip(p=0.3),
    transforms.RandomRotation(5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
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
batch_size = 16  # ViT模型较大，使用较小的批次大小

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

# -------------------------- 7. 修复的Vision Transformer模型 --------------------------
class FixedThermalViT(nn.Module):
    def __init__(self, num_classes=2, model_size='base'):
        super().__init__()
        
        # 根据模型大小加载不同的ViT变体
        if model_size == 'base':
            original_model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
            in_features = 768  # ViT-Base的特征维度
        else:
            raise ValueError(f"不支持的ViT模型大小: {model_size}")
        
        # 使用完整的ViT模型，但替换分类头
        self.vit = original_model
        
        # 保存原始分类器的输入特征数
        original_head = self.vit.heads.head
        in_features = original_head.in_features
        
        # 替换分类头
        self.vit.heads = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, 512),
          
            nn.Linear(512, num_classes)
        )
        
        # 权重初始化
        self._initialize_head_weights()
        print(f"使用ViT-{model_size}模型，特征维度: {in_features}")
    
    def _initialize_head_weights(self):
        """初始化分类头权重"""
        for m in self.vit.heads:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        return self.vit(x)

model = FixedThermalViT(
    num_classes=len(train_dataset.classes), 
    model_size='base'
).to(device)
print("修复后的热图像Vision Transformer模型初始化完成")

# 测试前向传播
print("测试前向传播...")
try:
    with torch.no_grad():
        test_input = torch.randn(2, 3, 224, 224).to(device)
        test_output = model(test_input)
        print(f"前向传播测试成功！输出形状: {test_output.shape}")
except Exception as e:
    print(f"前向传播测试失败: {e}")

# ViT的冻结策略 - 简化版本
def freeze_vit_layers_simple(model, freeze_ratio=0.7):
    """简化版的ViT冻结策略"""
    # 计算总参数和可训练参数
    total_params = sum(p.numel() for p in model.parameters())
    
    # 冻结编码器的前面部分层
    encoder_layers = list(model.vit.encoder.layers.children())
    total_layers = len(encoder_layers)
    freeze_layers = int(total_layers * freeze_ratio)
    

    
    # 冻结patch嵌入
    for param in model.vit.conv_proj.parameters():
        param.requires_grad = False
        frozen_count += param.numel()
    
    # 冻结位置编码和类别token
    for param in model.vit.encoder.parameters():
        if hasattr(param, 'requires_grad'):
            param.requires_grad = False
            frozen_count += param.numel()
    
    # 解冻后面的编码器层
    for i, layer in enumerate(encoder_layers):
        if i >= freeze_layers:
            for param in layer.parameters():
                param.requires_grad = True
                trainable_count += param.numel()
    
    # 分类头参数全部可训练
    for param in model.vit.heads.parameters():
        trainable_count += param.numel()
        param.requires_grad = True
    
    print(f"ViT参数冻结完成：")
    print(f"冻结比例: {freeze_ratio:.1%} ({freeze_layers}/{total_layers} 层)")
    print(f"冻结参数: {frozen_count/1024**2:.2f}M")
    print(f"可训练参数: {trainable_count/1024**2:.2f}M")

freeze_vit_layers_simple(model, freeze_ratio=0.7)

# -------------------------- 8. 稳定的训练策略 --------------------------
# ViT优化器设置
optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-4,
    weight_decay=0.01,
    betas=(0.9, 0.999)
)

# 学习率调度
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=20,
    gamma=0.5
)

# 使用稳定的损失函数
criterion = StableCrossEntropyLoss(weight=class_weights)

print("优化器、调度器、损失函数初始化完成")

# -------------------------- 9. 修复的训练循环（50个epoch） --------------------------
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

num_epochs = 50
best_val_acc = 0.0
best_val_loss = float('inf')

train_metrics = {'loss': [], 'acc': []}
val_metrics = {'loss': [], 'acc': []}

save_path = 'E:/all image/dataset+/stable_thermal_vit_model.pth'
print(f"\n开始修复后的热图像Vision Transformer训练（共{num_epochs}个epoch）")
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
            
            # 梯度清零
            optimizer.zero_grad(set_to_none=True)
            
            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # 反向传播
            loss.backward()
            
            # 检查梯度
            grad_norm = gradient_monitor.check_gradients(model)
            grad_norms.append(grad_norm)
            
            # 梯度裁剪
            if grad_norm > gradient_monitor.max_grad_norm:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 
                    max_norm=gradient_monitor.max_grad_norm,
                    norm_type=2
                )
            
            # 优化步骤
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
        print(f"LR: {current_lr:.2e} | 平均梯度: {avg_grad_norm:.4f}")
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
        import traceback
        traceback.print_exc()
        continue

total_time = time.time() - start_time
print(f"\n总训练时间：{total_time/60:.2f}分钟")
