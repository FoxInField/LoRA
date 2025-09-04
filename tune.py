# 2022302111123 朱鹏辉
import os
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPProcessor, CLIPModel
from peft import LoraConfig, get_peft_model
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from sklearn.model_selection import train_test_split

# 设置 Matplotlib 支持中文
mpl.rcParams['font.sans-serif'] = ['SimHei']
mpl.rcParams['axes.unicode_minus'] = False


# 数据集类
class ArchitecturalDataset(Dataset):
    def __init__(self, data, processor):
        """Initialize dataset, load data, no augmentation"""
        self.data = data
        self.processor = processor

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path = self.data.iloc[idx]['image_path']
        text = self.data.iloc[idx]['text']

        image = Image.open(img_path).convert("RGB")
        return {'image': image, 'text': text}


# 自定义 collate_fn
def custom_collate_fn(batch, processor):
    """Custom batch processing to ensure consistent tensor sizes"""
    images = [item['image'] for item in batch]
    texts = [item['text'] for item in batch]

    inputs = processor(
        images=images,
        return_tensors="pt",
        padding=True
    )

    return {
        'pixel_values': inputs['pixel_values'],
        'labels': texts
    }


# 分类模型（CLIP + 分类头）
class CLIPClassifier(nn.Module):
    def __init__(self, clip_model, num_classes):
        super().__init__()
        self.vision_model = clip_model.vision_model
        feature_dim = clip_model.vision_model.config.hidden_size
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, pixel_values):
        outputs = self.vision_model(pixel_values=pixel_values)
        image_features = outputs.pooler_output
        logits = self.classifier(image_features)
        return logits


# 训练器类
class CLIPFinetuner:
    def __init__(self, model_name, train_data, val_data, test_data, method="lora", batch_size=8, learning_rate=2e-5,
                 num_epochs=15):
        """Initialize trainer, load model and data"""
        self.model_name = model_name
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.method = method
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 加载处理器和模型
        self.processor = CLIPProcessor.from_pretrained(model_name, local_files_only=True)
        clip_model = CLIPModel.from_pretrained(model_name, local_files_only=True)

        # 获取类别数
        self.text_candidates = list(set(train_data['text']))
        self.label_to_idx = {label: idx for idx, label in enumerate(self.text_candidates)}
        num_classes = len(self.text_candidates)

        # 配置模型
        if method == "lora":
            lora_config = LoraConfig(
                r=32,
                lora_alpha=64,
                target_modules=["q_proj", "v_proj"],
                lora_dropout=0.05
            )
            clip_model.vision_model = get_peft_model(clip_model.vision_model, lora_config)
        elif method == "head_only":
            # 冻结 vision_model
            for param in clip_model.vision_model.parameters():
                param.requires_grad = False
        elif method == "full_finetune":
            pass  # 不冻结，直接训练 vision_model
        else:
            raise ValueError(f"Unknown method: {method}")

        # 初始化分类模型
        self.model = CLIPClassifier(clip_model, num_classes).to(self.device)

        # 加载数据集
        self.train_dataset = ArchitecturalDataset(train_data, self.processor)
        self.val_dataset = ArchitecturalDataset(val_data, self.processor)
        self.test_dataset = ArchitecturalDataset(test_data, self.processor)
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=lambda batch: custom_collate_fn(batch, self.processor)
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=lambda batch: custom_collate_fn(batch, self.processor)
        )
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=lambda batch: custom_collate_fn(batch, self.processor)
        )

        # 设置优化器
        params_to_optimize = (
            list(self.model.classifier.parameters()) if method == "head_only"
            else list(self.model.vision_model.parameters()) + list(self.model.classifier.parameters())
        )
        self.optimizer = torch.optim.AdamW(
            params_to_optimize,
            lr=learning_rate,
            weight_decay=1e-4
        )

    def compute_loss(self, logits, labels):
        """Compute classification loss"""
        label_indices = torch.tensor([self.label_to_idx[label] for label in labels], device=self.device)
        return nn.functional.cross_entropy(logits, label_indices)

    def evaluate(self, loader):
        """Evaluate accuracy and loss on given loader"""
        self.model.eval()
        correct = 0
        total = 0
        total_loss = 0.0
        with torch.no_grad():
            for batch in loader:
                pixel_values = batch['pixel_values'].to(self.device)
                labels = batch['labels']

                logits = self.model(pixel_values=pixel_values)
                loss = self.compute_loss(logits, labels)
                total_loss += loss.item() * len(labels)

                predicted_indices = logits.argmax(dim=1)
                for i, label in enumerate(labels):
                    predicted_label = self.text_candidates[predicted_indices[i]]
                    if predicted_label == label:
                        correct += 1
                    total += 1

        accuracy = correct / total if total > 0 else 0
        avg_loss = total_loss / total if total > 0 else 0
        return accuracy, avg_loss

    def train(self):
        """Train model and record metrics"""
        train_losses = []
        val_accuracies = []
        val_losses = []
        best_val_accuracy = 0.0
        patience = 5
        counter = 0

        for epoch in range(self.num_epochs):
            self.model.train()
            epoch_train_loss = 0.0
            total_samples = 0

            for batch in self.train_loader:
                pixel_values = batch['pixel_values'].to(self.device)
                labels = batch['labels']

                logits = self.model(pixel_values=pixel_values)
                loss = self.compute_loss(logits, labels)

                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()

                epoch_train_loss += loss.item() * len(labels)
                total_samples += len(labels)

            avg_train_loss = epoch_train_loss / total_samples
            train_losses.append(avg_train_loss)

            val_accuracy, val_loss = self.evaluate(self.val_loader)
            val_accuracies.append(val_accuracy)
            val_losses.append(val_loss)

            print(
                f"[{self.method}] Epoch {epoch}: Train Loss = {avg_train_loss:.4f}, Val Accuracy = {val_accuracy:.4f}, Val Loss = {val_loss:.4f}")

            # 早停
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                counter = 0
            else:
                counter += 1
                if counter >= patience:
                    print(f"[{self.method}] Early stopping at epoch {epoch}")
                    break

        # 测试集评估
        test_accuracy, test_loss = self.evaluate(self.test_loader)
        print(f"[{self.method}] Final Test Accuracy = {test_accuracy:.4f}, Test Loss = {test_loss:.4f}")

        return train_losses, val_accuracies, val_losses, test_accuracy, test_loss

    def save_model(self, output_dir):
        """Save model and processor"""
        os.makedirs(output_dir, exist_ok=True)
        self.model.vision_model.save_pretrained(os.path.join(output_dir, "vision_model"))
        self.processor.save_pretrained(os.path.join(output_dir, "processor"))
        torch.save(self.model.classifier.state_dict(), os.path.join(output_dir, "classifier.pt"))
        print(f"[{self.method}] Model saved to: {output_dir}")


# 绘制比较图表
def plot_comparison(results, num_epochs, output_file="comparison_metrics.png"):
    """Plot comparison of accuracy and loss across methods"""
    plt.figure(figsize=(12, 10))

    # 验证准确率
    plt.subplot(2, 1, 1)
    for method, metrics in results.items():
        plt.plot(range(len(metrics['val_accuracies'])), metrics['val_accuracies'], marker='o',
                 label=f'{method} Val Accuracy')
    plt.title('验证准确率随 Epoch 变化')
    plt.xlabel('Epoch')
    plt.ylabel('准确率')
    plt.grid(True)
    plt.legend()

    # 测试损失
    plt.subplot(2, 1, 2)
    for method, metrics in results.items():
        plt.plot(range(len(metrics['val_losses'])), metrics['val_losses'], marker='s', label=f'{method} Val Loss')
    plt.title('验证损失随 Epoch 变化')
    plt.xlabel('Epoch')
    plt.ylabel('损失')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_file)
    print(f"Comparison chart saved to: {output_file}")
    plt.close()


# 保存结果表格
def save_results_table(results, output_file="comparison_results.csv"):
    """Save comparison results to CSV"""
    data = {
        'Method': [],
        'Final Val Accuracy': [],
        'Final Val Loss': [],
        'Final Test Accuracy': [],
        'Final Test Loss': []
    }
    for method, metrics in results.items():
        data['Method'].append(method)
        data['Final Val Accuracy'].append(metrics['val_accuracies'][-1])
        data['Final Val Loss'].append(metrics['val_losses'][-1])
        data['Final Test Accuracy'].append(metrics['test_accuracy'])
        data['Final Test Loss'].append(metrics['test_loss'])

    df = pd.DataFrame(data)
    df.to_csv(output_file, index=False)
    print(f"Results table saved to: {output_file}")


# 主函数
if __name__ == "__main__":
    model_name = "openai/clip-vit-base-patch32"
    train_csv = "dataset_splits/train.csv"
    test_csv = "dataset_splits/test.csv"
    output_dir = "clip_finetuned"
    batch_size = 8
    learning_rate = 2e-5
    num_epochs = 15

    # 加载数据并划分验证集
    train_data = pd.read_csv(train_csv)
    test_data = pd.read_csv(test_csv)
    train_data, val_data = train_test_split(train_data, test_size=0.1, random_state=42, stratify=train_data['text'])

    # 定义实验方法
    methods = ["head_only", "full_finetune", "lora"]
    results = {}

    # 运行实验
    for method in methods:
        print(f"\nRunning experiment with method: {method}")
        finetuner = CLIPFinetuner(
            model_name, train_data, val_data, test_data,
            method=method, batch_size=batch_size, learning_rate=learning_rate, num_epochs=num_epochs
        )
        train_losses, val_accuracies, val_losses, test_accuracy, test_loss = finetuner.train()
        # finetuner.save_model(os.path.join(output_dir, method))
        results[method] = {
            'train_losses': train_losses,
            'val_accuracies': val_accuracies,
            'val_losses': val_losses,
            'test_accuracy': test_accuracy,
            'test_loss': test_loss
        }

    # 生成比较图表和表格
    plot_comparison(results, num_epochs)
    save_results_table(results)
